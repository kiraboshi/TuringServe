import unittest
import history
from score import attestation_digest,BLOCK_ORDER,score,ROSTER,GATES,F,LIMIT


def study():
    arms=[]
    for sid,e in ROSTER.items():
        for i in range(4):
            hint=i in (1,2)
            active=hint and e['eligible']
            rows=[dict(kind=p['kind'],request=p['hint_request' if hint else 'request'],
                       answer=p['answer'],lcp=p['lcp'],total=p['total'],done=True,
                       finish='stop',wall_ns=10000) for p in e['transitions']]
            rows[1]['wall_ns']=(900000 if active else 1000000)-(e['timed']-1)*10000
            launch=(1+BLOCK_ORDER.index(sid)*800+i*150)*10**9
            arms.append(dict(launch_ns=launch,cleanup_ns=launch+90*10**9,sid=sid,arm=i,run=f'{sid}/{i}',block=str(sid),hint=hint,
                             server_log_sha256=history.digest([sid,i]),task_ids=list(map(str,range(len(rows)))),
                             audit=dict.fromkeys(GATES,True),hint_action=active,
                             history=history.expected(e,hint),history_sha256=history.digest(history.expected(e,hint)),rows=rows))
            arms[-1]['attestation_sha256']=attestation_digest(arms[-1])
    return arms


def shift(arms,sid,i,key,delta):
    a=arms[4*(sid-1)+i]
    next(r for r in a['rows'] if r['kind']==key)['wall_ns']+=delta
    a['attestation_sha256']=attestation_digest(a)


class Decisions(unittest.TestCase):
    def test_exact_median_and_wins(self):
        s=score(study())
        self.assertEqual(s['eligible_for_pilot_design'],[40,48])
        for k,v in s['orders'].items():
            self.assertEqual(v['median_reduction'],F(1,10))
            self.assertEqual(v['wins'],24 if k=='combined' else 12)

    def test_control_equality_and_one_ns(self):
        a=study()
        for sid in range(1,17):
            for i in (1,2):
                if sid<=4:shift(a,sid,i,'opener',20000)
                else:
                    shift(a,sid,i,'one_shot',400)
                    shift(a,sid,i,'opener',-400)
        s=score(a)
        self.assertTrue(s['study_pass'])
        self.assertEqual(s['orders']['combined']['pooled_regression'],LIMIT)
        shift(a,5,1,'unrelated',1)
        self.assertFalse(score(a)['study_pass'])

    def test_individual_veto(self):
        a=study()
        shift(a,6,2,'one_shot',401)
        s=score(a)
        self.assertLess(s['orders']['on_off']['pooled_regression'],LIMIT)
        self.assertFalse(s['study_pass'])

    def test_one_order_and_unrounded_midpoint(self):
        a=study()
        for sid in range(5,9):shift(a,sid,1,'opener',1)
        s=score(a)
        self.assertTrue(s['orders']['combined']['passes'])
        self.assertTrue(s['orders']['on_off']['passes'])
        self.assertEqual(s['orders']['off_on']['median_reduction'],F(199999,2000000))
        self.assertFalse(s['study_pass'])

    def test_short_noise_measured_without_credit(self):
        a=study()
        for sid in range(1,5):shift(a,sid,1,'opener',-300000)
        shift(a,5,1,'opener',100000)
        s=score(a)
        self.assertEqual(s['orders']['off_on']['length_class'][16]['median_reduction'],F(3,10))
        self.assertEqual(s['orders']['off_on']['wins'],11)
        self.assertFalse(s['study_pass'])

    def test_arm_integrity(self):
        a=study()
        with self.assertRaisesRegex(ValueError,'missing arm'):score(a[:-1])
        with self.assertRaisesRegex(ValueError,'duplicate arm'):score(a+[a[0]])
        a[1]['rows'],a[13]['rows']=a[13]['rows'],a[1]['rows']
        with self.assertRaisesRegex(ValueError,'session mismatch'):score(a)

    def test_short_history(self):
        for k,v in [('hint_action',True),('history_sha256','a'*64)]:
            a=study()
            a[1][k]=v
            with self.assertRaises(ValueError):score(a)

    def test_failed_audit_and_truth(self):
        for gate in GATES:
            a=study()
            a[-1]['audit'][gate]=False
            with self.assertRaises(ValueError):score(a)
        a=study()
        a[-1]['rows'][-1]['answer']='wrong'
        with self.assertRaises(ValueError):score(a)

    def test_excluded_diagnostics(self):
        a=study()
        for key in ('warmup','truth_edit'):shift(a,10,1,key,10**10)
        self.assertEqual(score(a),score(study()))

    def test_pooled_by_time_and_identity(self):
        a=study()
        shift(a,1,1,'opener',20000)
        s=score(a)
        self.assertEqual(s['orders']['off_on']['pooled_regression'],F(20000,4240000))
        for field in ('block','run'):
            a=study()
            a[4][field]=a[0][field]
            with self.assertRaises(ValueError):score(a)

    def test_same_session_control_offset(self):
        a=study()
        shift(a,7,1,'unrelated',500)
        shift(a,7,1,'one_shot',-500)
        s=score(a)
        self.assertTrue(s['study_pass'])
        self.assertEqual(s['contrasts'][6]['turn_delta_ns']['unrelated'],500)
        self.assertEqual(s['status'],'gate pass with flags')
        self.assertEqual(s['eligible_for_pilot_design'],[])
        self.assertEqual(s['control_flags'],[dict(sid=7,order='off_on',kind='unrelated',
                         off_ns=10000,on_ns=10500,regression=F(1,20),flagged=True)])

    def test_sensitivity(self):
        a=study()
        for sid in range(1,5):
            shift(a,sid,1,'opener',-200000)
        for sid in range(5,10):
            shift(a,sid,1,'opener',10000)
        s=score(a)
        self.assertTrue(s['study_pass'])
        self.assertEqual(s['orders']['off_on']['median_reduction'],F(1,10))
        self.assertEqual(s['orders']['off_on']['capped_short_median'],F(9,100))
        self.assertEqual(s['status'],'inconclusive')
        self.assertEqual(s['eligible_for_pilot_design'],[])

    def test_short_history_rehashed(self):
        a=study()
        for arm in a[:4]:
            row=next(r for r in arm['history'] if r['kind']=='return')
            self.assertEqual([n for op,n,x in row['events'] if op=='save'],[244])
            row['events'].insert(-1,['save',224,2])
            arm['history_sha256']=history.digest(arm['history'])
        with self.assertRaisesRegex(ValueError,'ordered checkpoint history'):score(a)

    def test_raw_history(self):
        from test_r118_replay import log_text
        for sid,e in ROSTER.items():
            for hint in (False,True):
                hist=history.expected(e,hint)
                rows=[dict(evidence=dict(task=str(i),cache=int(1<=i<e['timed']),
                          hint=int(i==1 and hint),total=p['total'],lcp=p['lcp'],
                          events=h['events'],tail=h['tail']))
                      for i,(p,h) in enumerate(zip(e['transitions'],hist))]
                raw=''.join(log_text([row])+f"id  0 | task {i} | stop processing: n_tokens = {p['total']+len(p['answer'])}, truncated = 0\n"
                            for i,(row,p) in enumerate(zip(rows,e['transitions'])))
                counts=[r['cache_n'] for r in hist]
                first=next(x for x in raw.splitlines() if 'created context checkpoint' in x)+'\n'
                direct=next(x for x in raw.splitlines() if 'r118 direct' in x)+'\n'
                marker=next(x for x in raw.splitlines() if 'r114 cache=' in x)+'\n'
                for bad in [raw+first,first+raw,raw+direct,marker+raw,
                            raw.replace(first,first.replace('task 0','task 999')),
                            raw.replace(first,first.split(' | ')[-1]),
                            raw.replace(first,'').replace('id  0 | task 1 | created',first+'id  0 | task 1 | created',1),
                            raw.replace('truncated = 0','truncated = 1',1),
                            raw.replace('n_tokens = 36, truncated','n_tokens = 37, truncated',1)]:
                    with self.assertRaises(ValueError):history.from_log(e,hint,bad,counts)
                parsed=history.from_log(e,hint,raw,counts)
                self.assertEqual(parsed['history_sha256'],history.digest(hist))
                with self.assertRaises(ValueError):
                    history.from_log(e,hint,raw.replace('n_past = 13,','n_past = 12,',1),counts)

    def test_coordinator_sensitivity(self):
        a=study()
        for i in (1,2):
            for sid in range(1,11):
                shift(a,sid,i,'opener',-300000 if sid<=4 else 50000)
        result=score(a)
        self.assertTrue(result['study_pass'])
        self.assertEqual(result['status'],'inconclusive')
        self.assertEqual(result['eligible_for_pilot_design'],[])
        for s in result['orders'].values():
            self.assertEqual(s['median_reduction'],F(1,10))
            self.assertEqual(s['capped_short_median'],F(1,20))

    def test_control_edges(self):
        for i in (1,2):
            for u,o,outcome in [(200,200,'pilot design only'),(201,199,'gate pass with flags'),
                                (199,201,'gate pass with flags'),(201,200,'no-go')]:
                a=study()
                shift(a,5,i,'unrelated',u)
                shift(a,5,i,'one_shot',o)
                shift(a,5,i,'opener',-u-o)
                r=score(a)
                self.assertEqual(r['status'],outcome)
                self.assertEqual(bool(r['eligible_for_pilot_design']),u==o==200)
                self.assertEqual(bool(r['control_flags']),max(u,o)>200)

    def test_chronology(self):
        for delay in (-16,300,800):
            a=study()
            for k in ('launch_ns','cleanup_ns'):
                a[3][k]+=delay*10**9
            a[3]['attestation_sha256']=attestation_digest(a[3])
            with self.assertRaises(ValueError):score(a)

    def test_short_and_intermediate(self):
        for sid,e in list(ROSTER.items())[:10]:
            for hint in (False,True):
                rows=history.expected(e,hint)
                events={r['kind']:r for r in rows}
                saves=[n for op,n,x in events['return']['events'] if op=='save']
                length=e['length']
                self.assertEqual(saves,[length+26] if sid<=4 else [length+6,length+26])
                self.assertEqual(events['edit']['cache_n'],e['candidate'] if hint and 7<=sid<=10 else 0)
                self.assertEqual(events['truth_append']['events'][-1][1],length+22)
                for row in rows:
                    if row['kind'].startswith('retry_'):
                        self.assertEqual(row['cache_n'],e['candidate'] if hint and sid>4 else length)

    def test_attestation_binding(self):
        for key,value in [('server_log_sha256','a'*64),('launch_ns',10),('run','other'),
                          ('cleanup_ns',100*10**9)]:
            a=study()
            a[0][key]=value if not key.endswith('_ns') else a[0][key]+1
            with self.assertRaisesRegex(ValueError,'attestation drift'):
                score(a)
        a=study()
        a[0]['task_ids'].reverse()
        with self.assertRaisesRegex(ValueError,'attestation drift'):score(a)
        a=study()
        a[1]['server_log_sha256']=a[0]['server_log_sha256']
        a[1]['attestation_sha256']=attestation_digest(a[1])
        with self.assertRaisesRegex(ValueError,'log identity'):score(a)

    def test_reattested_impossible_diagnostics(self):
        for kind in ('warmup','truth_edit','truth_one_shot'):
            arms=study()
            arm=arms[0]
            next(r for r in arm['rows'] if r['kind']==kind)['wall_ns']=181_000_000_000
            arm['attestation_sha256']=attestation_digest(arm)
            with self.assertRaisesRegex(ValueError,'all rows exceed arm duration'):
                score(arms)

    def test_all_rows_exact_bounds(self):
        for seconds,limit,reason in [(90,90,'arm duration'),(150,120,'request window')]:
            arms=study()
            arm=arms[3]
            arm['cleanup_ns']=arm['launch_ns']+seconds*10**9
            spare=limit*10**9-sum(r['wall_ns'] for r in arm['rows'])
            shift(arms,1,3,'warmup',spare//2)
            shift(arms,1,3,'truth_edit',spare-spare//2)
            self.assertTrue(score(arms)['study_pass'])
            shift(arms,1,3,'truth_one_shot',1)
            with self.assertRaisesRegex(ValueError,'all rows exceed '+reason):
                score(arms)
