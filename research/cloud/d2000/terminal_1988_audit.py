"""Zero-call terminal audit and truthful partial export; no generation transport."""
import hashlib
import json
import os
from pathlib import Path
import traceback
from decimal import Decimal


def main():
    from kaggle_secrets import UserSecretsClient
    os.environ['KAGGLE_API_TOKEN']=UserSecretsClient().get_secret('KAGGLE_API_TOKEN')
    os.environ['D2000_CLOUD_PLATFORM']='kaggle'
    from kaggle import api
    from cloud.d1000.export import HASHES,sha
    from cloud.d1000.storage import info
    from cloud.d2000.storage import cloud_root,publish
    from cloud.d2000.generate import download,rows,encoded,export,write
    from cloud.d2000.checkpoint import inventory
    from cloud.d2000.kelly_quarantine import verify,REQUEST
    import runner
    base=cloud_root('kaggle');work=base/'terminal1988';work.mkdir(exist_ok=False)
    report={'schema':'d1988-terminal-private-audit/1','generation_calls':0,'training_calls':0,'judging_calls':0,'gpu':False,'status':'audit_started'}
    receipt=base/'000_terminal1988_audit.json'
    def save():write(receipt,report)
    save()
    try:
        store='scarletthe0116/uk-motor-qa-d2000-checkpoints';dest_store='scarletthe0116/uk-motor-qa-d2000-training'
        for ds,version in ((store,542),(dest_store,1),('scarletthe0116/uk-motor-qa-d2000-writer-v1',4)):
            d=info(api,ds);assert d.is_private and d.current_version_number==version
        incoming=work/'incoming'
        pp=download(api,store,542,'progress.json',incoming);progress=json.loads(pp.read_text())
        assert progress['status']=='kelly_blocked' and progress['records']==1656
        assert progress['generation_requests']==211 and progress['http_success_responses']==209
        mp=download(api,store,542,'migration_manifest.json',incoming);manifest=json.loads(mp.read_text());assert manifest['format']==1
        archive=download(api,store,542,'checkpoint.bin',incoming)
        session=work/'session';session.mkdir();runner.load_archive(archive,manifest,session)
        assert inventory(session)==manifest['files']
        run=session/'uk-insurance-QA-data-local/production-v1';folder=run/'d2000_v1'
        baseline=rows(run/'data/final/train.jsonl')+rows(run/'fast_unverified_v1/train.jsonl');added=rows(folder/'train.jsonl')
        assert sha(run/'data/final/train.jsonl')==HASHES['verified'] and sha(run/'fast_unverified_v1/train.jsonl')==HASHES['fast']
        assert sha(session/'uk-insurance-dslm-data/data/gold/gold_v2.jsonl')==HASHES['gold']
        assert len(baseline)==1000 and len(added)==656 and len({r['example_id'] for r in baseline+added})==1656
        frozen_sha=sha(folder/'milestones/D1500/train.jsonl')
        assert frozen_sha=='15bf087fe912519e36228da0d946881302eefc64a55fb6a6781f6eb63350abf2'
        assert hashlib.sha256(encoded(baseline+added[:500]).encode()).hexdigest()==frozen_sha
        state=json.loads((folder/'state.json').read_text());budget=json.loads((folder/'kelly_credit.json').read_text())
        quota=json.loads((run/'provider_usage/kelly.json').read_text());cache=run/'provider_cache/kelly'
        assert not state.get('active') and verify(state,budget,quota,cache)==1
        unknown=[(i,e) for i,e in enumerate(budget['entries']) if e.get('status') in ('unknown','reserved')]
        assert len(unknown)==2 and any(e['request_sha256']==REQUEST for _,e in unknown)
        diagnostics=[]
        for i,e in unknown:
            item={'budget_index':i,'request_sha256':e['request_sha256'],'status':e['status'],
                  'reservation_usd':e['charged_upper_usd'],'historical_quarantined':e['request_sha256']==REQUEST}
            h=cache/(e['request_sha256']+'.http_error.json')
            item['exact_raw_reply_present']=(cache/(e['request_sha256']+'.raw.json')).exists()
            if h.exists():
                value=json.loads(h.read_text())
                item.update({k:value[k] for k in ('http_status','raw_response_sha256','raw_response_bytes','raw_response_saved','secret_echo_blocked') if k in value})
            diagnostics.append(item)
        # Independently compare original cache bytes, ledger prefixes and old jobs.
        import tarfile
        olddir=work/'original_checkpoint'
        oldmp=download(api,store,447,'migration_manifest.json',olddir)
        assert sha(oldmp)=='5d48a272e3a01075d759a92c50a8e877ab09ebe48c8e4ef40a11960f03cad0e8'
        oldmanifest=json.loads(oldmp.read_text())
        oldarchive=download(api,store,447,'checkpoint.bin',olddir)
        assert sha(oldarchive)=='adec377023b084f657786787abb71101e3c7fea856dbb97dcbe0746ed13a0b31'
        prefix='uk-insurance-QA-data-local/production-v1/'
        mutable={prefix+'d2000_v1/'+n for n in ('state.json','kelly_credit.json','train.jsonl','excluded.jsonl')}
        mutable.add(prefix+'provider_usage/kelly.json')
        mutable.update('cloud-adapter/'+n for n in ('kelly_generation.py','kelly_http.py','kelly_quarantine.py'))
        unchanged=0
        for name,pin in oldmanifest['files'].items():
            assert name in manifest['files']
            if name not in mutable:
                assert sha(session/name)==pin
                unchanged+=1
        with tarfile.open(oldarchive) as tar:
            def oldjson(name):return json.loads(tar.extractfile(prefix+name).read())
            oldbudget=oldjson('d2000_v1/kelly_credit.json')
            oldquota=oldjson('provider_usage/kelly.json')
            oldstate=oldjson('d2000_v1/state.json')
            assert budget['entries'][:len(oldbudget['entries'])]==oldbudget['entries']
            assert quota['entries'][:len(oldquota['entries'])]==oldquota['entries']
            assert all(state['jobs'][k]==v for k,v in oldstate['jobs'].items())
            oldexcluded=[json.loads(x) for x in tar.extractfile(prefix+'d2000_v1/excluded.jsonl').read().splitlines() if x.strip()]
            current_excluded=rows(folder/'excluded.jsonl')
            assert current_excluded[:len(oldexcluded)]==oldexcluded
        report.update(original_immutable_files_verified=unchanged,original_request_ledger_prefixes_verified=True,
                      original_jobs_and_exclusions_preserved=True)
        known=sum((Decimal(e['charged_upper_usd']) for e in budget['entries'] if e['status']=='usage_recorded'),Decimal('0'))
        held=sum((Decimal(e['charged_upper_usd']) for _,e in unknown),Decimal('0'))
        new_known=sum((Decimal(e['charged_upper_usd']) for e in budget['entries'][86:] if e['status']=='usage_recorded'),Decimal('0'))
        report.update(status='full_checkpoint_verified',checkpoint=542,archive_sha256=manifest['archive_sha256'],
            manifest_sha256=sha(mp),inventory_files_verified=len(manifest['files']),records=1656,target=1988,partial=True,
            new_records_since_d1500=156,new_request_intents=44,new_saved_http_successes=43,
            source_generation_usage_cost_usd_conservative=str(known),new_usage_cost_usd_conservative=str(new_known),
            outstanding_generation_reservations_usd=str(held),outstanding_new_reservation_usd='6',
            exact_invoice_cost_verified=False,diagnostics=diagnostics,frozen_d1500_preserved=True,
            remaining_approved_unassigned_packages=progress['eligible_unassigned_packages'],unknowns_replayed=0)
        save()
        # Verify every saved row against the original source schema; do not alter rows.
        import jsonschema
        schema=json.loads((session/'uk-insurance-QA-data/config/dataset_schema.json').read_text())
        for row in baseline+added:jsonschema.validate(row,schema)
        oldpins={'uk_motor_qa_d1500.csv':'c8364a1665365f66c1f9767ca2aab48e3f3baa12cd10518ed2a5e23fb7c9970e',
                 'uk_motor_qa_d1500.jsonl':'15bf087fe912519e36228da0d946881302eefc64a55fb6a6781f6eb63350abf2',
                 'uk_motor_qa_d1500_manifest.json':'fda6271d3463205713169c7677ae65bf2e334f77e315b5b06a37cabd9aac6ba4',
                 'uk_motor_qa_d1500_quality_report.json':'a4eb62004b34990b1e6aa39d172da637ad33bcc842c629fe327bbfe22e267940'}
        for name,pin in oldpins.items():assert sha(download(api,dest_store,1,name,work/'original_export'))==pin
        destination=work/'partial_export';export(destination,baseline,added,schema,target_count=1988)
        quality=destination/'uk_motor_qa_d1988_quality_report.json';quality_value=json.loads(quality.read_text())
        quality_value.update(generation_status='kelly_blocked',target_reached=False,unresolved_generation_requests=2,
            new_unverified_rows_since_d1500=156,independent_verification_performed=False)
        write(quality,quality_value)
        manifest_path=destination/'uk_motor_qa_d1988_manifest.json';mv=json.loads(manifest_path.read_text())
        mv.update(generation_status='kelly_blocked',target_reached=False,
            files={p.name:sha(p) for p in destination.iterdir() if p.is_file() and p!=manifest_path})
        write(manifest_path,mv)
        assert info(api,store).current_version_number==542 and info(api,dest_store).current_version_number==1
        report['status']='partial_export_publish_intent';save()
        exported=publish(destination,dest_store)
        report.update(status='PARTIAL_EXPORT_AND_PRIVATE_READBACK_VERIFIED',export=exported,
            export_hashes={p.name:sha(p) for p in destination.iterdir() if p.is_file() and p.name!='dataset-metadata.json'},
            original_d1500_export_v1_verified=True,all_saved_rows_schema_validated=1656)
        save()
    except Exception as error:
        report.update(status='AUDIT_OR_EXPORT_BLOCKED',error_type=type(error).__name__,
            frames=[{'function':f.name,'line':f.lineno} for f in traceback.extract_tb(error.__traceback__)[-6:]])
        save()
    print(json.dumps(report))
