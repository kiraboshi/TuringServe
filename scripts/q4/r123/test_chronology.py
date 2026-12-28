import unittest
from copy import deepcopy
from chronology import timeline


class Timeline(unittest.TestCase):
    def test_binding(self):
        row=dict(position=0,start_s=1,send_s=1.05,end_s=2)
        arm=dict(rows=[row],launch_s=10,origin_s=20,cleanup_s=25)
        events=[['ready',11],['deadline',20.1],['post',21.01],
                ['cleanup',22.5],['released',23],['finished',24]]
        data=[[12,'guard',{}],[13,'guard',{}],[21.02,'guard',{}],
              [21.06,'dispatch',True],[22.01,'row',deepcopy(row)],
              [24.5,'release',{}],[25.01,'cleanup',25]]
        self.assertEqual(timeline(arm,events,data),[10**9])
        for source,i,j,value in [(events,2,1,20.5),(events,2,1,21.03),(data,3,0,21.04),
                                  (data,4,0,21.99),(data,4,2,{}),(events,4,1,22),
                                  (data,6,2,24),(data,3,2,False)]:
            modified=deepcopy(source)
            modified[i][j]=value
            with self.assertRaises(ValueError):
                timeline(arm,modified if source is events else events,modified if source is data else data)
