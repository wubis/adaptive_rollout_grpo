import itertools
from math import comb, sqrt
from pathlib import Path
import unittest

import numpy as np
from methods.first_token_value import (Draw, Predictor, coefficient_change, dot, group_gradient,
                                       reward_direction)
from research.dev013_audit import extract, rational
from research.run_dev013 import operational, ranks, spearman


class ValueTests(unittest.TestCase):
    def test_binary_coefficient_matches_direct_group_enumeration(self):
        from fixed8 import group_advantages
        for successes in range(5):
            a, b = 1+successes, 5-successes
            def avg(n):
                total = 0
                for bits in itertools.product([0, 1], repeat=n):
                    k = sum(bits)
                    probability = (comb(k+a-1,k)*comb(n-k+b-1,n-k)
                                   / comb(n+a+b-1,n) / comb(n,k))
                    weights = group_advantages(bits,group_size=n)
                    total += probability * sum(x*r for x,r in zip(weights,bits))/n
                return total
            self.assertAlmostEqual(coefficient_change(successes), avg(8)-avg(4),places=13)

    def test_group_objective_and_reference_derivatives_by_finite_difference(self):
        from fixed8 import group_advantages
        rows = [Draw(i%3,i+1,i%2) for i in range(8)]
        direction = {0:-0.3,1:0.9,2:0.1}
        ref = [0,1,1,2]
        def objective(eps):
            z = np.mean([np.exp(eps*direction[t]) for t in ref])
            log_ratios = [eps*direction[d.token]-np.log(z) for d in rows]
            weights = group_advantages([d.reward for d in rows])
            return np.mean([a*(np.exp(v)+d.length-1)/d.length for d,a,v in zip(rows,weights,log_ratios)])
        eps = 1e-5
        self.assertAlmostEqual((objective(eps)-objective(-eps))/(2*eps),dot(group_gradient(rows,ref),direction),places=9)
        rewards = np.array([d.reward for d in rows]); h = reward_direction([rows])
        def expected(eps):
            w = np.exp([eps*direction[d.token] for d in rows]);return np.average(rewards,weights=w)
        self.assertAlmostEqual((expected(eps)-expected(-eps))/(2*eps),7/8*dot(h,direction),places=9)
        self.assertAlmostEqual(sum(h.values()),0)

    def test_midrank_ties_and_undefined(self):
        np.testing.assert_allclose(ranks([5,1,1]),[3,1.5,1.5])
        self.assertAlmostEqual(spearman([1,2,3],[3,2,1]),-1)
        self.assertIsNone(spearman([1,1],[2,3]))

    def test_reservations_history_and_information_boundaries(self):
        ids = ['one','two','three']
        rows = [Draw(i%3,150+i,i%2) for i in range(16)]
        data = {p:list(rows) for p in ids}
        fit = Predictor.fit([rows]); before = fit.predict(rows[:4])
        settings = dict(max_answer_tokens=384,replay_budget=8000,random_seed=3)
        def replay():
            return operational('candidate',ids,data,dict.fromkeys(ids,10),fit,[rows],settings)
        result, ledger = replay()
        self.assertEqual(result['charged'],sum(r['actual'] for r in ledger))
        for row in ledger:
            self.assertLessEqual(row['cumulative']-row['actual']+row['reserved'],8000)
        self.assertEqual(result['history_tokens'], sum(r['actual'] for r in ledger if r['phase']=='history'))
        for p in ids:
            data[p][4:] = [Draw(313,d.length,1-d.reward) for d in data[p][4:]]
        self.assertEqual(before,fit.predict(rows[:4]))
        self.assertEqual(replay()[1],ledger)
        other = operational('candidate',ids,data,dict.fromkeys(ids,10),fit,[data['two']],settings)
        self.assertEqual(other[1],ledger)

    def test_literal_extraction_scope(self):
        self.assertEqual(extract(r'Answer: $\boxed{\frac{1}{4}}$.',False),rational('.25'))
        self.assertEqual(extract(r'\boxed{-1/2}',False),rational('-0.5'))
        for s in [r'\boxed{1/0}',r'\boxed{2} and \boxed{3}',r'\boxed{1} or 2',
                  'Problem: repeat\n'+r'\boxed{1}',r'\boxed{3x}',r'\boxed{2']:
            self.assertIsNone(extract(s,False))
        self.assertIsNone(extract(r'\boxed{2}',True))
