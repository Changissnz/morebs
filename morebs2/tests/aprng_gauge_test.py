from morebs2 import aprng_gauge,search_space_iterator
import numpy as np
import unittest

"""
py -m morebs2.tests.aprng_gauge_test  
"""

def equal_BatchIncrStruct_output(bis,wanted):
    stat = True 
    coll = []
    while stat:
        p = next(bis)
        stat = not (type(p) == type(None))
        if stat: coll.append(p)
    coll = np.array(coll) 
    return np.equal(coll,wanted).all() 

class TestBatchIncrStructMethods(unittest.TestCase):

    def test__BatchIncrStruct_argseq_1(self):
        bis = aprng_gauge.BatchIncrStruct(3,True,True,2)
        ans = [[0, 0],\
        [0, 1],\
        [0, 2],\
        [1, 0],\
        [1, 1],\
        [1, 2],\
        [2, 0],\
        [2, 1],\
        [2, 2]]
        assert equal_BatchIncrStruct_output(bis,ans)

    def test__BatchIncrStruct_argseq_2(self):
        bis = aprng_gauge.BatchIncrStruct(3,True,False,2)
        ans = [[0, 1],\
        [0, 2],\
        [1, 0],\
        [1, 2],\
        [2, 0],\
        [2, 1]]
        assert equal_BatchIncrStruct_output(bis,ans)

    def test__BatchIncrStruct_argseq_3(self):
        bis = aprng_gauge.BatchIncrStruct(3,False,True,2)
        ans =[[0, 0],\
        [0, 1],\
        [0, 2],\
        [1, 1],\
        [1, 2],\
        [2, 2]]
        assert equal_BatchIncrStruct_output(bis,ans)

    def test__BatchIncrStruct_argseq_4(self):
        bis = aprng_gauge.BatchIncrStruct(3,False,False,2)
        ans = [[0, 1],\
        [0, 2],\
        [1, 2]]
        assert equal_BatchIncrStruct_output(bis,ans)

class TestAPRNGGaugeMethods(unittest.TestCase):

    def test__coverage_of_sequence(self):
        vf = [0.0,3.0,7.0]
        rv = [0.0,10.0]
        max_radius = 1.0
        cov = aprng_gauge.coverage_of_sequence(vf,rv,max_radius)
        assert cov == 0.5

        max_radius = 2.0
        cov = aprng_gauge.coverage_of_sequence(vf,rv,max_radius)
        assert cov == 0.9

        max_radius = 1.5
        cov = aprng_gauge.coverage_of_sequence(vf,rv,max_radius)
        assert cov == 0.75

    def test__coverage_of_sequence__case2(self):
        C = np.array([1002.,1898.,1386.,170.,1770.,554.,42.,938.,426.,\
            1322.,810., 1706., 1194., 2090., 1578.]) 

        F = (np.float64(42.0), np.float64(2090.0))
        P = 127 

        X = aprng_gauge.coverage_of_sequence(C,F,P) 
        assert X == 0.99805 

        P2 = 128 
        X2 = aprng_gauge.coverage_of_sequence(C,F,P2) 

        P3 = 1000 
        X3 = aprng_gauge.coverage_of_sequence(C,F,P3) 

        assert X2 == X3 == 1.0 

    def test__normalized_uwpd(self):
        v = np.array([0,1,5,-10,12])
        rv = [-10,20]
        q0 = aprng_gauge.uwpd(v,accum_op = np.add)
        ans = sum([1, 5, 10, 12, 4, 11, 11, 15, 7, 22])
        assert q0 == ans

        q1 = aprng_gauge.max_float_uwpd(5,rv)
        nuwpd = aprng_gauge.normalized_float_uwpd(v,rv)
        assert np.round(ans / q1,5) == \
            nuwpd, "got {} wanted {}".format(nuwpd,ans/q1) 

    def test__to_noncontiguous_ranges(self):
        ranges = [[0,1],[0.7,1.5],[1.6,2.0],[1.65,2.3]]
        tnr = aprng_gauge.to_noncontiguous_ranges(ranges)
        assert tnr == [[0, 1.5], [1.6, 2.3]]

    def test__to_noncontiguous_ranges__case_2(self):
        rangez = [(-10,0),(-8,-7.5)]
        r = aprng_gauge.to_noncontiguous_ranges(rangez,is_sorted=False)
        assert r == [[np.float64(-10.0), np.float64(0.0)]]

        rangez2 = [(-10,0),(-8,-7.5),(-1,5),(6,7),(8,10)] 
        r2 = aprng_gauge.to_noncontiguous_ranges(rangez2,is_sorted=False)

        assert r2 == [[np.float64(-10.0), np.float64(5.0)],\
            [np.float64(6.0), np.float64(7.0)], [np.float64(8.0), np.float64(10.0)]]

    def test__complement_of_noncontiguous_ranges(self): 
        rangez = [(0,20),(30,42),(45,65),(75,91)]
        rv1 = (0,100)
        q = aprng_gauge.complement_of_noncontiguous_ranges(rangez,rv1)

        rv2 = (-30,120)
        q2 = aprng_gauge.complement_of_noncontiguous_ranges(rangez,rv2)

        assert q == [(20, 30), (42, 45), (65, 75), (91, 100)]
        assert q2 == [(-30, 0), (20, 30), (42, 45), (65, 75), (91, 120)]

    def test__vector_to_noncontiguous_range_indices(self): 
        rangez = [(0,20),(30,42),(45,65),(75,91)]
        v = [1,2,3,25,44,41,70,112]
        ncri = aprng_gauge.vector_to_noncontiguous_range_indices(v,rangez)
        ncri_sol = np.array([ 0,  0,  0, -1, -1,  1, -1, -1])
        assert np.all(ncri == ncri_sol)

    def test__neighbors_of_ncrange(self): 
        rangez = [(0,20),(30,42),(45,65),(75,91)]
        rv1 = (0,100)
        q = aprng_gauge.complement_of_noncontiguous_ranges(rangez,rv1)

        rv2 = (-30,120)
        q2 = aprng_gauge.complement_of_noncontiguous_ranges(rangez,rv2)

        nxx = aprng_gauge.neighbors_of_ncrange(rangez,q2,0)
        nxx1 = aprng_gauge.neighbors_of_ncrange(rangez,q2,1)
        nxx2 = aprng_gauge.neighbors_of_ncrange(rangez,q2,2)

        assert nxx == [(-30, 0), (20, 30)]
        assert nxx1 == [(20, 30), (42, 45)]
        assert nxx2 == [(42, 45), (65, 75)]

        nxx3 = aprng_gauge.neighbors_of_ncrange(q2,rangez,0)
        nxx4 = aprng_gauge.neighbors_of_ncrange(q2,rangez,1)
        nxx5 = aprng_gauge.neighbors_of_ncrange(q2,rangez,2)
        nxx6 = aprng_gauge.neighbors_of_ncrange(q2,rangez,3)
        nxx7 = aprng_gauge.neighbors_of_ncrange(q2,rangez,4)

        assert nxx3 == [None, (0, 20)]
        assert nxx4 == [(0, 20), (30, 42)]
        assert nxx5 == [(30, 42), (45, 65)]
        assert nxx6 == [(45, 65), (75, 91)]
        assert nxx7 == [(75, 91), None]

    def test__to_noncontiguous_bounds__case_1(self):
        BS1 = np.array([[2.,-2.,2.,-2.,-2.],[2,2,2,2,2]]).T
        BS2 = np.array([[2.,-10.,-2.,-2.,-2.],[6.,6.,2.,-2.,-2.]]).T 

        BS3 = np.array([[6.,2.,6.,-2.,-2.],[6.,6.,10.,-2.,-2.]]).T
        BS4 = np.array([[-2.,-10.,-10.,-2.,-2.],[-2.,-2.,-6.,-2.,-2.]]).T 

        BB = [BS4,BS2,BS1,BS3]
        C = aprng_gauge.to_noncontiguous_bounds(BB)

        C2 = [np.array([[ -2.,  -2.],
            [-10.,  -2.],
            [-10.,  -6.],
            [ -2.,  -2.],
            [ -2.,  -2.]]),\
            np.array([[2.,6.],\
            [-10.,   6.],\
            [ -2.,   2.],\
            [ -2.,   2.],\
            [ -2.,   2.]]),\
            np.array([[ 6.,  6.],\
            [ 2.,  6.],\
            [ 6., 10.],\
            [-2., -2.],\
            [-2., -2.]])]

        for c,c2 in zip(C,C2):
            assert np.all(c == c2) 

    def test__to_noncontiguous_bounds__case_2(self):
        BS1 = np.array([[-2.,-2.,-2.,-2.,-2.],[2,2,2,2,2]]).T
        BS2 = np.array([[1,1,1,1,1],[1.5,1.5,1.5,1.5,1.5]]).T 

        BS3 = np.array([[2.5,2.5,2.5,2.5,2.5],[3.5,3.5,3.5,3.5,3.5]]).T
        BS4 = np.array([[2.7,2.6,2.7,2.6,2.7],[4,4.3,4,4.3,4]]).T 

        BB = [BS4,BS2,BS1,BS3]

        C = aprng_gauge.to_noncontiguous_bounds(BB)

        C2 = [np.array([[2.5,4.],\
            [2.5, 4.3],\
            [2.5, 4. ],\
            [2.5, 4.3],\
            [2.5, 4. ]]),\
            np.array([[-2.,2.],\
            [-2.,2.],\
            [-2.,2.],\
            [-2.,2.],\
            [-2.,2.]])]

        for c,c2 in zip(C,C2):
            assert np.all(c == c2) 

    def test__index_based_weighted_distance(self): 
        p = 100 
        V = np.array([1,2,40,90]) 
        V2 = np.array([40,90,2,1]) 
        V3 = np.array([90,40,1,2]) 

        d1 = aprng_gauge.index_based_weighted_distance(p,V) 
        d2 = aprng_gauge.index_based_weighted_distance(p,V2) 
        d3 = aprng_gauge.index_based_weighted_distance(p,V3) 

        assert d1 == 515 < d2 == 770 < d3 == 819 

    def test_APRNGGauge__measure_cycle(self):

        bounds = np.array([[0,5],\
                        [0,5],\
                        [0,5]])

        start_point = np.zeros((3,))
        column_order = [2,1,0] # [0,1,2]
        ssi_hop = 5
        cycle_on = False
        cycle_is = 0

        ssi = search_space_iterator.SearchSpaceIterator(bounds,start_point,column_order,\
            ssi_hop,cycle_on,cycle_is)
        def fq():
            return np.sum(next(ssi)) 

        ap = aprng_gauge.APRNGGauge(fq,[0,15.],0.5) 
        term_func = lambda l,l2: not (l == l2).all() if type(l2) != type(None) else True 
        mc = ap.measure_cycle(term_func=term_func)
        assert mc == [0.83333, 0.18622]
        return

if __name__ == '__main__':
    unittest.main()