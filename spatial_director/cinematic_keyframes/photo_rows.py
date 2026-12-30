"""Small director → H3 writer → existing Stage 1. No UI or network work on import."""
import json
import math
import re
from . import autonomous as stage, autonomous_analysis as analysis
from . import autonomous_analysis_cache as cache, autonomous_catalog as catalog
from . import director_cache as disk, vision_client as client, library, photo_overrides
from .contracts import canonical_json, sha256_text

HEADERS = ('subject_definitions:', 'summary:', 'retention_analysis:',
           'detailed_description:', 'overall_soundscape:', 'non_diegetic_music:')


def section(skill, tag):
    left, right = '['+tag+']', '[/'+tag+']'
    if skill.count(left) != 1 or skill.count(right) != 1:
        raise ValueError('Expected exactly one ' + left)
    body, sep, _ = skill.split(left)[1].partition(right)
    if not sep or not body.strip():
        raise ValueError('Empty or malformed ' + left)
    return body.strip()


def ready_catalog(manifest, refs, images, system_prompt, skill, settings):
    # Identical input signature to Stage 2A, without encoding or sending images.
    opts = disk.normalized_request_options(**settings)
    opts.pop('api_key_scope', None)
    context = dict(references=[dict(picture=i, sha256=cache.digest(disk.strict_tensor_signature(x)))
                               for i,x in enumerate(images,1) if x is not None],
                   bindings=analysis.normalize_bindings(refs.get('reference_bindings') or []),
                   characters=sorted(refs.get('characters') or [],
                                     key=lambda c:(str(c.get('char_id') or ''),str(c.get('name') or ''))),
                   system_prompt_hash=disk.sha256_text(system_prompt),
                   skill_hash=disk.sha256_text(analysis.skill_section(skill)),
                   options=opts, schema=analysis.SCHEMA)
    name = library.resolve_library_name(manifest['library_id'])
    context = cache.photo_context(name, context)
    context_hash = cache.digest(context)
    try:
        cat = catalog.load(name,context_hash)
    except FileNotFoundError:
        return None
    scope = cache.review_scope(context)
    expected = {library.card_code(c):(c['card_id'],c['sha256'],cache.review_key(c, scope) or cache.review_key(c, context_hash)) for c in library.enabled_cards(manifest)}
    actual = {c['code']:(c['card_id'],c['image_sha256'],c.get('review_key')) for c in cat['cards']}
    if not expected or actual != expected or len(actual)!=len(cat['cards']):
        return None
    return cat


def timeline(rows,codes,duration):
    if not isinstance(rows,list) or not rows:
        raise ValueError('Empty rows')
    limit = math.floor(duration*24+0.5)
    shots,prev = [],-1
    for i,r in enumerate(rows):
        if not isinstance(r,dict) or set(r)!={'shot','frame','image'}:
            raise ValueError(f'rows[{i}]: shot, frame, image required')
        s,f,c=r['shot'],r['frame'],r['image']
        if type(s)!=int or s<1 or s not in (len(shots),len(shots)+1):
            raise ValueError(f'rows[{i}].shot: number shots from 1 without skips')
        if type(f)!=int or not prev<f<limit or (i==0 and f!=0):
            raise ValueError(f'rows[{i}].frame: start at zero, increasing, max {limit-1}')
        if c=='MISSING':
            raise ValueError(f'MISSING shot {s}, frame {f}')
        if not isinstance(c,str) or c not in codes:
            raise ValueError(f'rows[{i}].image: unknown gallery code')
        if s>len(shots):
            if shots:
                shots[-1]['end_s']=f/24
            shots.append(dict(shot_id=f'S{s:02}',start_s=f/24,end_s=duration,
                              transition_in='CUT' if shots else 'START',keyframes=[]))
        keys=shots[-1]['keyframes']
        keys.append(dict(card_id=c,time_s=f/24,role='ACTION' if keys else 'START'))
        prev=f
    return dict(schema=stage.TIMELINE_SCHEMA,fps=24,duration_s=duration,shots=shots)



def compact_photo_rows(rows):
    result, removed = [], []
    for row in rows:
        previous = result[-1] if result else None
        if (previous is not None and previous['shot'] == row['shot']
                and previous['image'] == row['image'] and row['image'] != 'MISSING'):
            removed.append(dict(row))
        else:
            result.append(dict(row))
    return result, removed

def checked_prompt(text, count):
    if not isinstance(text,str):
        raise ValueError('Empty prompt')
    lines=[x.strip() for x in text.strip().splitlines()]
    pos=[i for i,x in enumerate(lines) if x in HEADERS]
    if (tuple(lines[i] for i in pos)!=HEADERS or pos[0]!=0 or
        any(not any(lines[a+1:b]) for a,b in zip(pos,pos[1:]+[len(lines)]))):
        raise ValueError('Expected six complete H3 sections')
    details='\n'.join(lines[pos[3]+1:pos[4]])
    if re.findall(r'\[Shot (\d+)\]',details)!=[str(i+1) for i in range(count)]:
        raise ValueError('H3 shot labels differ from timeline')
    if '<Subject ' not in text or '<Picture ' not in text or '<Video ' in text or '<Audio ' in text:
        raise ValueError('Expected Picture/Subject bindings only for this workflow')
    tags = re.findall(r'</?d>', text)
    if tags != ['<d>', '</d>'] * (len(tags) // 2):
        raise ValueError('Unbalanced dialogue tags')
    return text.strip()


def request(url,body,key,timeout):
    res=client._request_json(client.endpoint(url,'/chat/completions'),method='POST',
                             payload=body,api_key=key,timeout=timeout)
    choices = res.get('choices') if isinstance(res, dict) else None
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ValueError('DeepSeek returned no completion choices.')
    choice = choices[0]
    reason = choice.get('finish_reason')
    if reason not in ('stop', 'tool_calls'):
        details = [f"finish_reason={reason or 'missing'}", f"MAX TOKENS={body['max_tokens']}"]
        usage = res.get('usage') or {}
        for field in ('prompt_tokens', 'completion_tokens'):
            if isinstance(usage, dict) and isinstance(usage.get(field), int):
                details.append(f'{field}={usage[field]}')
        hint = {'length': 'The output or context token limit was reached.',
                'content_filter': 'DeepSeek filtered the response.',
                'insufficient_system_resource': 'DeepSeek ran out of resources. Run again to resume.',
                'aborted': 'DeepSeek interrupted generation. Run again to resume.'}
        raise ValueError(f"{hint.get(reason, 'DeepSeek returned an unfinished response.')} ({', '.join(details)})")
    if not isinstance(choice.get('message'), dict):
        raise ValueError('DeepSeek returned no completion message.')
    return choice['message']


def check_settings(skill, settings):
    director=section(skill,'AUTONOMOUS_DIRECTOR')
    writer=section(skill,'AUTONOMOUS_H3_PROMPTER')
    url=settings['base_url'].strip().rstrip('/')
    if settings['provider']!='DeepSeek' or url not in ('https://api.deepseek.com','https://api.deepseek.com/v1','https://api.deepseek.com/beta'):
        raise ValueError('Photo rows requires the official DeepSeek endpoint')
    return director, writer, url


def run(take,manifest,cat,skill,settings,api_key,raw,send=request,interrupted=lambda:None,
        photo_choices="", on_plan=None):
    director,writer,url=check_settings(skill, settings)
    cards={c['code']:c for c in cat['cards']}
    duration=take['duration_s']
    def obj(props):
        return dict(type='object',properties=props,required=list(props),additionalProperties=False)
    item=obj(dict(shot=dict(type='integer'),frame=dict(type='integer'),
                  image=dict(type='string',enum=sorted(cards)+['MISSING'])))
    fn=dict(name='timeline',description='Chronological photo assignments',strict=True,
            parameters=obj(dict(rows=dict(type='array',items=item))))
    def call(name,system,data,parse,**extra):
        interrupted()
        base='https://api.deepseek.com/beta' if name=='director' else url
        messages=[dict(role='system',content=system),
                  dict(role='user',content=json.dumps(data,ensure_ascii=False,separators=(',',':')))]
        body,_=client.build_payload(settings['model'],messages,temperature=settings['temperature'],
                    top_p=settings['top_p'],max_tokens=settings['max_tokens'],
                    provider='DeepSeek', thinking=settings.get('thinking', 'OFF') if name == 'writer' else 'OFF')
        body.update(extra)
        def signature(payload, seed):
            return cache.digest(['photo_rows_2',name,base,payload,cat['catalog_hash'],seed])
        seed = settings['seed'] if name == 'writer' else 0
        sig=signature(body, seed)
        folder=cache.root().parent/'photo_rows_v1'/name
        path=folder/(sig+'.json')
        with disk._key_lock('photo_rows:'+sig):
            read_key, read_path = sig, path
            if not path.exists():
                # Previous releases keyed the plan by seed and capped both token budgets.
                budgets = [body['max_tokens']]
                if body['max_tokens'] > 8192:
                    budgets.append(8192)
                for budget in budgets:
                    for prior_seed in dict.fromkeys((seed, settings['seed'])):
                        candidate = signature({**body, 'max_tokens': budget}, prior_seed)
                        candidate_path = folder/(candidate+'.json')
                        if candidate_path.is_file():
                            read_key, read_path = candidate, candidate_path
                            break
                    if read_key != sig:
                        break
            try:
                entry=json.loads(read_path.read_text(encoding='utf-8'))
                if entry['key']!=read_key or entry['checksum']!=cache.digest(entry['value']):
                    raise ValueError('Cache integrity error: '+str(read_path))
                value=entry['value']
                hit=True
            except FileNotFoundError:
                try:
                    msg=send(base,body,api_key,settings['timeout'])
                except (ValueError, client.VisionClientError) as error:
                    raise ValueError(f'{name.upper()}: {error}') from error
                value=msg.get('tool_calls') if name=='director' else msg.get('content')
                hit=False
            raw[name]=dict(cache='HIT' if hit else 'MISS',response=value)
            try:
                result=parse(value)
            except (ValueError, KeyError, TypeError, IndexError) as error:
                raise ValueError(f'{name.upper()}: {error}') from error
            if not hit or (name == 'director' and read_key != sig):
                disk.atomic_write_json(path,dict(key=sig,value=value,checksum=cache.digest(value)))
            return result
    def parse(calls):
        if not isinstance(calls,list) or len(calls)!=1 or calls[0]['function']['name']!='timeline':
            raise ValueError('Expected one timeline call')
        doc=json.loads(calls[0]['function']['arguments'])
        if not isinstance(doc,dict) or set(doc)!={'rows'}:
            raise ValueError('Expected rows only')
        timeline(doc['rows'],cards,duration)  # Validate the complete director response first.
        rows, removed = compact_photo_rows(doc['rows'])
        return rows, removed, timeline(rows,cards,duration)
    brief=[]
    for c in cards.values():
        card={k:c.get(k) for k in ('code','camera','description','relationships','quality_warnings')}
        card['subjects']=[{k:s.get(k) for k in ('char_id','identity_status','action','posture',
            'gaze_direction','speech_visibility','screen_position','left_hand','right_hand')} for s in c['subjects']]
        for subject, brief_subject in zip(c['subjects'], card['subjects']):
            if subject.get('identity_source') == 'user':
                brief_subject['identity_source'] = 'user'
        brief.append(card)
    rows,removed,doc=call('director',director,dict(take=take,cards=brief,fps=24,last_frame=math.floor(duration*24+0.5)-1),
        parse,tools=[dict(type='function',function=fn)],
        tool_choice={'type':'function','function':{'name':'timeline'}})
    stage._check_gallery(manifest)
    slots = [dict(shot_id=shot['shot_id'], frame=stage._frame(key['time_s']), time_s=key['time_s'],
                  role=key['role'], code=key['card_id'], card_uuid=cards[key['card_id']]['card_id'])
             for shot in doc['shots'] for key in shot['keyframes']]
    editor = photo_overrides.storyboard_editor(manifest, take, slots)
    plan = dict(scope=editor['scope'], library_id=manifest['library_id'], slots=slots)
    if on_plan:
        on_plan(plan)
    stored = json.loads(photo_choices) if photo_choices else {}
    if not isinstance(stored, dict):
        raise ValueError('Invalid saved photo choices in Vision Director.')
    choices = stored.get(editor['scope'], {})
    legacy = stored.get('_legacy', [])
    if not isinstance(legacy, list) or not all(isinstance(item, dict) for item in legacy):
        raise ValueError('Invalid saved PHOTO selection.')
    # Legacy indices refer to one complete plan. An index beyond the last
    # slot proves that plan was longer, even if some other indices overlap.
    slot_indices = {str(i) for i in range(len(slots))}
    other_plans = {item['scope'] for item in legacy
                   if isinstance(item.get('choices'), dict) and any(
                       key not in slot_indices and re.fullmatch(r'[1-9][0-9]*', key)
                       for key in item['choices'])}
    legacy = [item for item in legacy if item['scope'] not in other_plans]
    def legacy_scope(prompt):
        digest = sha256_text(canonical_json(dict(doc, prompt=prompt)))
        return photo_overrides.choice_scope(manifest['library_id'], [take, digest], editor['originals'])

    if legacy and not choices:
        # Older workflows keyed PHOTO by the original writer's text, which could
        # have been generated with a different seed. Match its exact local receipt.
        pending = {item['scope'] for item in legacy}
        matches = []
        folder = cache.root().parent/'photo_rows_v1'/'writer'
        for path in folder.glob('*.json'):
            try:
                entry = json.loads(path.read_text(encoding='utf-8'))
                prompt = entry['value']
                scope = legacy_scope(prompt)
                if scope not in pending or entry['key'] != path.stem or entry['checksum'] != cache.digest(prompt):
                    continue
            except (OSError, ValueError, KeyError, TypeError):
                continue
            matches.extend(item['choices'] for item in legacy if item['scope'] == scope)
            pending.remove(scope)
            if not pending:
                break
        if not matches or any(m != matches[0] for m in matches):
            plan['unconfirmed'] = sorted({item['scope'] for item in legacy})
            if on_plan:
                on_plan(plan)
            raise ValueError('Подтвердите фото в галерее Vision Director: прежний выбор PHOTO не удалось однозначно привязать к этому дублю.')
        choices = matches[0]
        plan['legacy_scopes'] = sorted({item['scope'] for item in legacy} - pending)
    try:
        replacements = photo_overrides.resolve_choices(choices, editor, manifest)
    except ValueError:
        if plan.get('legacy_scopes') and on_plan:
            plan['unconfirmed'] = plan['legacy_scopes']
            on_plan(plan)
        raise
    if legacy and replacements and editor['scope'] not in stored:
        plan['adopted'] = choices
        if on_plan:
            on_plan(plan)
    if replacements:
        rows = [dict(row, image=replacements[i]['code']) if i in replacements else row
                for i, row in enumerate(rows)]
        doc = timeline(rows, cards, duration)
    selected=[dict(**r,time_s=r['frame']/24) for r in rows]
    if replacements:
        for i in replacements:
            selected[i]['selected_by_user'] = True
        writer += ("\nFor each timeline row marked selected_by_user, use the assigned photograph's "
                   "analysis as the visual reference at that exact shot and frame. Describe its "
                   "composition, viewpoint and visible subjects there. Maintain visual continuity "
                   "between the listed keys. Preserve the take's action, spoken words, speakers, "
                   "speech timing and shot boundaries.")
    doc['prompt']=call('writer',writer,dict(take=take,timeline=selected,
        photos={r['image']:cards[r['image']] for r in rows}),lambda x:checked_prompt(x,len(doc['shots'])))
    if not replacements:
        plan['legacy_scope'] = legacy_scope(doc['prompt'])
    interrupted()
    doc={key:doc[key] for key in ("schema","fps","duration_s","prompt","shots")}
    data=stage.build_autonomous_keyframe_data(doc,manifest,take,{k:plan[k] for k in ('scope','library_id','slots')})
    report=['PHOTO ROWS / STAGE 1',*(k+' '+v['cache'] for k,v in raw.items()),
            f'DIRECTOR KEYS: {len(rows)+len(removed)}', f'DUPLICATE KEYS REMOVED: {len(removed)}',
            f'FINAL KEYS: {len(rows)}', f"UNIQUE PHOTOS: {len({r['image'] for r in rows})}",
            f"SHOTS: {len(doc['shots'])}"]
    if other_plans:
        report.append('Прежние замены фото сохранены для другого плана с большим числом ключевых кадров.')
    for r, slot in zip(rows, slots):
        manual = f" (Ваш выбор, исходное {slot['code']})" if r['image'] != slot['code'] else ''
        report.append(f"S{r['shot']:02} | {r['frame']:03} | {r['frame']/24:.3f}s | {r['image']}{manual}")
    return doc['prompt'],data,'\n'.join(report)


def gallery_assignments(packet_text):
    """UI only. Use immutable card UUIDs, keep repeated assignments."""
    packet=json.loads(packet_text)
    grouped={}
    for g in packet['guides']:
        grouped.setdefault(g['card_uuid'],[]).append({
            'code':g['card_id'],'shot_id':g['shot_id'],'time_s':g['time_s'],
            'frame':g['frame_index'],'role':g['role']})
    return grouped
