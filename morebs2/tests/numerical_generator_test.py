from morebs2 import numerical_generator
import numpy as np
from collections import OrderedDict,defaultdict
from math import ceil 
from copy import deepcopy
from operator import add 
import unittest

'''
py -m morebs2.tests.numerical_generator_test  
'''
class TestNumericalGeneratorClass(unittest.TestCase):

    def test_CycleMap__random_map(self):
        vr = numerical_generator.CycleMap.random_cycle_map(5)
        ##print("VR")
        ##print(vr)

        f = numerical_generator.CycleMap.is_valid_map(vr)
        ##print("F: ", f)
        assert f, "random cycle map is not cycle"

        q = OrderedDict()
        x = [(3,1),(1,3),(2,4),(4,2)]
        for k,v in x:
            q[k] = v

        f2 = numerical_generator.CycleMap.is_valid_map(q)
        ##print("F2: ", f2)
        assert not f2, "non-cyclic map"
        return

    def test__generate_possible_binary_sequences(self):
        g = numerical_generator.generate_possible_binary_sequences(5, [])
        g = list(g)
        assert len(g) == 2 ** 5, "incorrect generation"

        # uncomment for viewing
        '''
        for g_ in g:
            print(g_)
        '''

    def test__random_npoint_from_point_in_bounds(self):

        bounds = np.array([[-100,100.0],\
                        [-100,100.0],\
                        [-100,100.0],\
                        [-100,100.0],\
                        [-100,100.0],\
                        [-100,100.0]])
        r = 200.0

        # case point on >= 1 of the bound extremes
        p1 = np.array([-100,100,-99,80,95.0,-100])
        for i in range(100):
            p2 = numerical_generator.random_npoint_from_point_in_bounds(bounds,p1,r)
            assert type(p2) != type(None)
        return

    def test__random_npoint_from_point(self):
        r = 200.0

        # case point on >= 1 of the bound extremes
        p1 = np.array([-100,100,-99,80,95.0,-100])
        for i in range(100):
            p2 = numerical_generator.random_npoint_from_point(p1,r)
            assert type(p2) != type(None)
        return

    def test__CycleMap__next(self): 
        cm = numerical_generator.CycleMap(5)
        d = OrderedDict({10:13,13:74,74:21,21:16,16:10})
        cm.set_map(d)
        q = set() 

        for i in range(10): 
            q_ = next(cm) 
            q |= {q_}
        assert len(q) == 5 

        cm = numerical_generator.CycleMap(7)
        f = numerical_generator.CycleMap.random_cycle_map(7)
        cm.set_map(f) 
        q = set()
        for i in range(10): 
            q_ = next(cm) 
            q |= {q_}
        assert len(q) == 7

    def test__prg_seqsort_ties(self): 
        prg0 = numerical_generator.prg__constant(5)
        prg4 = numerical_generator.prg__n_ary_alternator(s0=3,s1=25,start=1) 
        R2 = ["3","52432","cat","DGO","bingo","ROGUE", "rauchu", "NOBODIES","12,55","32","43,10,13","12"] 
        Q = [(40,r) for r in R2] 
        vf = lambda x: x[1] 
        rq = numerical_generator.prg_seqsort_ties(Q,prg4,vf) 

        assert rq == [(40, '12'), (40, '12,55'), (40, '3'), \
            (40, '32'), (40, '43,10,13'), (40, '52432'), \
            (40, 'DGO'), (40, 'NOBODIES'), (40, 'ROGUE'), \
            (40, 'bingo'), (40, 'cat'), (40, 'rauchu')]

        Q2 = [(prg4(),r) for r in R2] 
        Q2.extend([(prg4(),r) for r in R2]) 
        Q2.extend([(prg4(),r) for r in R2]) 

        vf2 = lambda x: x[0] 
        rq2 = numerical_generator.prg_seqsort_ties(Q2,prg4,vf2) 
        rq3 = numerical_generator.prg_seqsort_ties(Q2,prg0,vf2) 

        assert rq2 == [(3, '32'), (3, 'NOBODIES'), \
            (4, '43,10,13'), (4, '12,55'), (5, '12'), \
            (5, '32'), (6, '3'), (6, '43,10,13'), \
            (7, '52432'), (7, '12'), (8, 'cat'), \
            (9, 'DGO'), (10, 'bingo'), (11, 'ROGUE'), \
            (12, 'rauchu'), (13, 'NOBODIES'), (14, '12,55'), \
            (15, '32'), (16, '3'), (16, '43,10,13'), \
            (17, '52432'), (17, '12'), (18, 'cat'), (18, '3'), \
            (19, 'DGO'), (19, '52432'), (20, 'bingo'), (20, 'cat'), \
            (21, 'ROGUE'), (21, 'DGO'), (22, 'rauchu'), \
            (22, 'bingo'), (23, 'NOBODIES'), (23, 'ROGUE'), \
            (24, '12,55'), (24, 'rauchu')]

        assert rq3 == [(3, 'NOBODIES'), (3, '32'), (4, '12,55'), \
            (4, '43,10,13'), (5, '32'), (5, '12'), (6, '43,10,13'), \
            (6, '3'), (7, '12'), (7, '52432'), (8, 'cat'), (9, 'DGO'), \
            (10, 'bingo'), (11, 'ROGUE'), (12, 'rauchu'), \
            (13, 'NOBODIES'), (14, '12,55'), (15, '32'), \
            (16, '43,10,13'), (16, '3'), (17, '12'), (17, '52432'), \
            (18, '3'), (18, 'cat'), (19, '52432'), (19, 'DGO'), \
            (20, 'cat'), (20, 'bingo'), (21, 'DGO'), (21, 'ROGUE'), \
            (22, 'bingo'), (22, 'rauchu'), (23, 'ROGUE'), (23, 'NOBODIES'), \
            (24, 'rauchu'), (24, '12,55')]

    def test__prg_partition_for_sz(self): 
        import random 
        random.seed(100)

        lc = numerical_generator.LCG(32,3901)
        def prg1_(): 
            def f(): 
                return next(lc) 
            return f 

        prg1 = prg1_() 
        S = 100
        num_sets = 100 
        p1 = numerical_generator.prg_partition_for_sz(S,num_sets,prg1,0.0)
        assert p1 == [1] * 100 

        num_sets = 50 
        p2 = numerical_generator.prg_partition_for_sz(S,num_sets,prg1,0.0)
        assert p2 == [2] * 50

        prg1 = prg1_() 
        num_sets = 50 
        p3 = numerical_generator.prg_partition_for_sz(S,num_sets,prg1,0.5)
        assert p3 == [30, 18, 4, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, \
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, \
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, \
            1, 1, 1],"got {}".format(p3)
        assert sum(p3) == 100 


        num_sets = 50 
        p4 = numerical_generator.prg_partition_for_sz(S,num_sets,prg1,0.1)
        assert p4 == [31, 3, 8, 12, 1, 1, 1, 1, 1, 1, 1, 1, 1, \
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, \
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, \
            1, 1, 1],"got {}".format(p4) 
        assert sum(p4) == 100 

        num_sets = 15 
        p5 = numerical_generator.prg_partition_for_sz(S,num_sets,prg1,0.1)
        assert p5 == [56, 27, 5, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], \
            "got {}".format(p5) 
        assert sum(p5) == 100 

        num_sets = 4
        p6 = numerical_generator.prg_partition_for_sz(S,num_sets,prg1,0.1)
        assert p6 == [86, 2, 9, 3], "got {}".format(p6) 
        assert sum(p6) == 100 

        prng = numerical_generator.prg__LCG(-4,5,2,29)
        S = 100
        num_sets = 20
        prt = numerical_generator.prg_partition_for_sz(S,num_sets,prng,0.0)
        assert prt == [5, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 26]
        assert sum(prt) == 100 

    def test__prg_partition_for_float(self):
        F = 50. 
        df = 60
        prg = numerical_generator.prg__LCG(144,544,-32,4012) 
        var = 0.25 
        P = numerical_generator.prg_partition_for_float(F,df,prg,var,n=1000,rounding_depth=5)
        P_sol = np.array([0.2, 0.4, 1. , 0.5, 0.7, \
            0.2, 0.6, 0.1, 0.1, 1.2, 0.6, 0.3, 0.5,\
            1.7, 2.2, 0.1, 1.8, 0.1, 0.8, 0.2, 0.7, \
            1.5, 0.3, 0.4, 0.4, 1.5, 0.1, 0.1, 0.7, \
            1.6, 2.1, 1.5, 0.3, 0.5, 1.4, 1.5, 0.8, \
            2.7, 2.2, 0.2, 0.3, 1.8, 0.8, 0.2, 0.6, \
            0.7, 0.4, 0.7, 1.1, 0.6, 0.6, 0.6, 1.8, \
            1.5, 0.6, 0.5, 1.2, 1.3, 0.5, 0.4])

        assert np.sum(P) == F
        assert np.all(P == P_sol) 

        df2 = 20
        P2 = numerical_generator.prg_partition_for_float(F,df2,prg,var,n=1000,rounding_depth=5)
        assert np.sum(P2) == F

        df3 = 600 
        P3 = numerical_generator.prg_partition_for_float(F,df3,prg,var,n=1000,rounding_depth=5)
        assert np.sum(P3) == F

    def test__prg_partition_for_float__type2(self):
        F = 50. 
        df = 5 
        prg = numerical_generator.prg__LCG(-15.4,753.1,-87.5,-9011.5757)

        q = numerical_generator.prg_partition_for_float__type2(F,df,prg,m=1)
        assert np.sum(q) == F 

        df2 = 35 
        q2 = numerical_generator.prg_partition_for_float__type2(F,df2,prg,m=1.5)
        assert np.sum(q) == F 

    def test__vector_modulo_in_bounds__case_1(self): 
        v = np.array([100,-154,321,556]) 
        b = np.array([[90,112],[100,254],[321,2000],[555,1000]]) 

        q = numerical_generator.vector_modulo_in_bounds(v,b)
        assert np.all(q == np.array([102, 100, 642, 666]))

    def test__prg_to_prg__LCG_sequence__v2__case_1(self): 
        prg = numerical_generator.prg__LCG(45.6,-715.4,17.55,1000.55) 
        num_lcgs = 10 
        mod_scale_range = [1.,3+1/7] 
        X = numerical_generator.prg_to_prg__LCG_sequence__v2(prg,num_lcgs,mod_scale_range) 

        first_outputs = [625.7056,950.52743,1522.44792,2437.77862,\
            38.05182,1628.68617,1096.39338,54.33255,902.97148,\
            527.00874]

        for (i,x) in enumerate(X):
            y = round(x(),5) 
            assert first_outputs[i] == y 

    def test__prg_unique_sequence__case_1(self): 
        
        # subcase 1 
        prg = numerical_generator.prg__constant(5)
        Q = numerical_generator.prg_unique_sequence(prg,10)
        assert Q == [10, 30, 15, 25, 20, 35, 5, 40, 50, 45]

        # subcase 2 
        prg2 = numerical_generator.prg__LCG(1,2,1,10) 
        Q2 = numerical_generator.prg_unique_sequence(prg2,20) 
        assert Q2 == [8, 12, 18, 17, 1, 13, 7, 14, 6, 10, 16, 11, 4, 3, 22, 15, 2, 9, 19, 5]
        assert len(set(Q2)) == 20 

        # subcase 3 
        prg3 = numerical_generator.prg__constant(0)
        Q3 = numerical_generator.prg_unique_sequence(prg3,15)
        assert Q3 == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 0]

    def test__prg_uniform_partition_sequence__case_1(self): 

        S = [i for i in range(50)] 
        psize = 37 
        prg = numerical_generator.prg__LCG(-5.25,156.24,-123.4,-703.5) 

        # subcase 1 
        L = numerical_generator.prg_uniform_partition_sequence(S,psize,prg) 

        L_ = [] 
        for l in L: L_.extend(l) 

        assert sorted(L_) == sorted(S) 

        S2 = [i % ceil(i / 1.7) for i in range(1,101)] 
        assert len(set(S2)) < len(S2)

        # subcase 2 
        psize2 = 9 
        L2 = numerical_generator.prg_uniform_partition_sequence(S2,psize2,prg) 
        lengths = [len(l) for l in L2]
        assert lengths == [11, 12, 11, 11, 11, 11, 11, 11, 11]

        L2_ = [] 
        for l2 in L2: L2_.extend(l2) 
        assert sorted(L2_) == sorted(S2) 

        # subcase 3
        psize3 = 20 
        L3 = numerical_generator.prg_uniform_partition_sequence(S2,psize3,prg) 
        lengths2 = [len(l) for l in L3]
        assert lengths2 == [5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5]

        L3_ = [] 
        for l3 in L3: L3_.extend(l3) 
        assert sorted(L3_) == sorted(S2) 

    """
    demonstrates the `distribute_remainder_evenly` feature. 
    """ 
    def test__prg_uniform_partition_sequence__case_2(self): 

        S = [i for i in range(50)] 
        psize = 22   
        prg = numerical_generator.prg__LCG(-5.25,156.24,-123.4,-703.5) 

        # subcase 1: distributes remainder evenly 
        q = numerical_generator.prg_uniform_partition_sequence(S,psize,prg,distribute_remainder_evenly=True)
        L = [len(q_) for q_ in q] 
        assert L == [3, 2, 2, 3, 2, 2, 2, 2, 3, 2, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2]

        # subcase 2: does not distribute remainder evenly 

        q2 = numerical_generator.prg_uniform_partition_sequence(S,psize,prg,distribute_remainder_evenly=False)
        L2 = [len(q_) for q_ in q2] 
        assert L2 == [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 8, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]

    def test__prg_safe_uniform_partition_sequence__case_1(self): 
        S = [i for i in range(50)] 
        psize = 100  
        prg = numerical_generator.prg__LCG(-5.25,156.24,-123.4,-703.5) 

        q = numerical_generator.prg_safe_uniform_partition_sequence(S,psize,prg)

        C = defaultdict(int) 
        for q_ in q: C[len(q_)] += 1 
        assert C == defaultdict(int,{0:50,1:50}) 

        psize2 = 22 
        q2 = numerical_generator.prg_safe_uniform_partition_sequence(S,psize2,prg)
        L = [len(q) for q in q2] 
        assert L == [2, 8, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]

    def test__prg_pair_to_pr_bi_prg__case_1(self): 

        prg1 = numerical_generator.prg__LCG(735.52,-25.3,352.352,14353.3)
        prg2 = numerical_generator.prg__LCG(687.52,-52.53,372.11,24357.3)

        # subcase: prg outputs identical values to `prg1` 
        pr = 1.0 
        prg3 = numerical_generator.prg_pair_to_pr_bi_prg(\
            deepcopy(prg1),deepcopy(prg2),pr,merge_op=add)

        q0,q1 = [],[]
        for _ in range(100): 
            x0 = round(prg1(),5)
            x1 = round(prg3(),5)

            q0.append(x0)
            q1.append(x1) 
        assert q0 == q1 

        # subcase: prg outputs identical values to `prg2` 
        pr2 = 0.0 
        prg4 = numerical_generator.prg_pair_to_pr_bi_prg(\
            deepcopy(prg1),deepcopy(prg2),pr2,merge_op=add)

        r0,r1 = [],[]
        for _ in range(100): 
            x0 = round(prg2(),5)
            x1 = round(prg4(),5)

            r0.append(x0)
            r1.append(x1) 
        assert r0 == r1 

    def test__prg_pair_to_pr_bi_prg__case_2(self): 

        prg1 = numerical_generator.prg__LCG(735.52,-25.3,352.352,14353.3)
        prg2 = numerical_generator.prg__LCG(687.52,-52.53,372.11,24357.3)

        # subcase: is_simultaneous_output = True 
        pr3 = 0.5 
        prg5 = numerical_generator.prg_pair_to_pr_bi_prg(\
            deepcopy(prg1),deepcopy(prg2),pr3,merge_op=add,\
            is_simultaneous_output=True)

        s0,s1,s2 = [],[],[] 
        for _ in range(100): 
            x0 = round(prg1(),5)
            x1 = round(prg2(),5) 
            x2 = round(prg5(),5)

            s0.append(x0)
            s1.append(x1) 
            s2.append(x2) 

        c = defaultdict(int) 
        for i in range(100): 
            if s2[i] == s0[i]: 
                c[0] += 1 
            elif s2[i] == s1[i]: 
                c[1] += 1 
            else: 
                continue 
                c[1] += 1 
        assert c == defaultdict(int, {0: 35, 1: 65}), "got {}".format(c) 

        # subcase 2:  is_simultaneous_output = False 
        prg6 = numerical_generator.prg_pair_to_pr_bi_prg(\
            deepcopy(prg1),deepcopy(prg2),pr3,merge_op=add,\
            is_simultaneous_output=False)

        s0,s1,s2 = [],[],[] 
        for _ in range(100): 
            x0 = round(prg1(),5)
            x1 = round(prg2(),5) 
            x2 = round(prg6(),5)

            s0.append(x0)
            s1.append(x1) 
            s2.append(x2) 

        c = defaultdict(int) 
        c2 = defaultdict(int)
        for i in range(100): 
            if s2[i] == s0[i]: 
                c[0] += 1 
            elif s2[i] == s1[i]: 
                c[1] += 1 
            else: 
                pass 

            if s2[i] in s0: 
                c2[0] += 1 
            elif s2[i] in s1: 
                c2[1] += 1 
            else: 
                pass 
            
        assert c == defaultdict(int, {1: 7}), "got {}".format(c) 
        assert c2 == defaultdict(int, {0: 29, 1: 71}), "got {}".format(c2) 

if __name__ == '__main__':
    unittest.main()
