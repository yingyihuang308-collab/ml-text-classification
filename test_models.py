"""Behavior checks for updates, generalization and feature boundaries."""
import unittest
import numpy as np
from models import Perceptron, text_features, WORDS

class ModelTests(unittest.TestCase):
    def test_one_update(self):
        model=Perceptron(max_iter=1,shuffle=False).fit([[2.,3.]],[0])
        np.testing.assert_array_equal(model.coef_,[-2,-3])
        self.assertEqual(model.intercept_,-1)

    def test_separable_and_held_out(self):
        model=Perceptron(max_iter=100).fit([[-3,-1],[-1,-2],[1,2],[3,1]],[0,0,1,1])
        np.testing.assert_array_equal(model.predict([[-2,-2],[2,2]]),[0,1])
        self.assertEqual(model.mistakes_[-1],0)

    def test_nonseparable_stops(self):
        model=Perceptron(max_iter=7).fit([[0],[0]],[0,1])
        self.assertEqual(model.n_iter_,7)

    def test_features(self):
        x=text_features(['THE theatre','the theatre',''], 'engineered')
        np.testing.assert_array_equal(x[0],x[1])
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(x[0,44+WORDS.index('the')],.5)
        self.assertEqual(text_features(['t h'],'engineered')[0,26],0)
        self.assertEqual(text_features(['aaa'],'letter_counts')[0,97],3)
        np.testing.assert_allclose(text_features(['aa bb'],'letter_frequency')[0,:2],[.5,.5])

if __name__=='__main__':
    unittest.main()
