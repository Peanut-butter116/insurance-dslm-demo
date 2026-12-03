"""Capture exact HTTP error replies privately; never retry or release reservations."""
import hashlib
import json
import os
from pathlib import Path
import re
import urllib.error
import urllib.request

from cloud.d2000.storage import cloud_root

BASE = 'https://ai.kelly.cloud/v1'


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def private_bytes(path, content):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    temp=path.with_suffix(path.suffix+'.tmp')
    with temp.open('wb') as stream:
        temp.chmod(0o600);stream.write(content)
    temp.replace(path)


def complete(values, body, cache, request_hash, providers):
    """Hosted-only, one POST. The existing dispatcher owns credit/quota decisions.

    HTTP errors remain blocked by the caller. This function only preserves their
    exact response bytes for later reconciliation; it never classifies a 5xx as
    an uncharged or replayable request.
    """
    cloud_root(os.environ.get('D2000_CLOUD_PLATFORM','colab'))
    if body.get('model') != 'grok-4.6' or not re.fullmatch(r'[0-9a-f]{64}',request_hash):
        raise RuntimeError('Unapproved Kelly model or request identity')
    key=values.get('KELLY_API_KEY')
    if not key:raise providers.SafeAPIError('Kelly credential unavailable')
    cache=Path(cache)
    req=urllib.request.Request(BASE+'/chat/completions',data=json.dumps(body).encode(),
        headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
    try:
        with urllib.request.build_opener(NoRedirect()).open(req,timeout=300) as response:
            return json.loads(response.read()),dict(response.headers)
    except urllib.error.HTTPError as error:
        raw=error.read();headers=dict(error.headers or {})
        sensitive=key.encode() in raw
        path=cache/(request_hash+'.http_error.bin')
        if not sensitive:private_bytes(path,raw)
        metadata={'request_sha256':request_hash,'http_status':error.code,
            'raw_response_sha256':hashlib.sha256(raw).hexdigest(),
            'raw_response_bytes':len(raw),'raw_response_saved':not sensitive,
            'secret_echo_blocked':sensitive,
            'headers':{k:v for k,v in headers.items() if k.lower() in
                ('x-request-id','request-id','x-oneapi-request-id','retry-after','date','content-type')},
            'retry_authorised':False,'usage_or_completion_outcome_inferred':False}
        private_bytes(cache/(request_hash+'.http_error.json'),json.dumps(metadata,indent=2).encode())
        if error.code==429:raise providers.QuotaPause('kelly',providers.retry_after(headers)) from None
        raise providers.SafeAPIError('Kelly HTTP '+str(error.code)+'; error receipt saved privately') from None
    except (urllib.error.URLError,TimeoutError,OSError,json.JSONDecodeError) as error:
        # No response body exists for these cases. Never fabricate one.
        raise providers.SafeAPIError('Kelly transport '+type(error).__name__+'; no automatic retry') from None
