from GaussianFilter import *
import numpy as np

class KF(GaussianFilter):
    """
    Kalman Filter class. Implements the :class:`GaussianFilter` interface for the particular case of the Kalman Filter.
    """
    def __init__(self, Ak, Bk, Hk, Vk, x0, P0, *args):
        """
        Constructor of the KF class.

        :param Ak: Transition matrix of the motion model
        :param Bk: Input matrix of the motion model
        :param Hk: Observation matrix of the observation model
        :param Vk: Noise projection matrix of the motion model
        :param x0: initial mean of the state vector
        :param P0: initial covariance matrix
        :param args: arguments to be passed to the parent class
        """
        self.Ak: np.ndarray = Ak
        self.Bk: np.ndarray = Bk
        self.Hk: np.ndarray = Hk
        self.Vk: np.ndarray = Vk
        self.xk_1 = x0
        self.Pk_1 = P0
        super().__init__(x0, P0, *args)

    def Prediction(self, uk, Qk, xk_1=None, Pk_1=None):
        """
        Prediction step of the Kalman Filter.

        :param uk: input vector
        :param Qk: covariance matrix of the motion model noise
        :param xk_1: previous mean state vector
        :param Pk_1: previous covariance matrix
        :return xk_bar, Pk_bar: current mean state vector and covariance matrix
        """
        # logging for plotting
        self.xk_1 = xk_1 if xk_1 is not None else self.xk_1
        self.Pk_1 = Pk_1 if Pk_1 is not None else self.Pk_1

        self.uk = uk
        self.Qk = Qk  # store the input and noise covariance for logging

        # KF equations begin here

        # TODO: To be implemented by the student
        self.xk_bar = np.matmul(self.Ak, self.xk_1) + np.matmul(self.Bk, self.uk)
        self.Pk_bar = np.matmul(self.Ak, np.matmul(self.Pk_1, self.Ak.T)) + self.Qk

        return self.xk_bar, self.Pk_bar  # returns the predicted state vector

    def Update(self, zk, Rk, xk_bar=None, Pk_bar=None):
        """
        Update step of the Kalman Filter.

        :param zk: observation vector
        :param Rk: covariance of the observation model noise
        :param xk_bar: predicted mean state vector
        :param Pk_bar: predicted covariance matrix
        :return xk.Pk:  current mean state vector and covariance matrix
        """
        # logging for plotting
        self.xk_bar = xk_bar if xk_bar is not None else self.xk_bar
        self.Pk_bar = Pk_bar if Pk_bar is not None else self.Pk_bar
        self.zk = zk
        self.Rk = Rk  # store the observation and noise covariance for logging

        # KF equations begin here

        # TODO: To be implemented by the student
        K_gain = np.matmul(self.Pk_bar, np.matmul(self.Hk.T, np.linalg.inv(np.matmul(self.Hk, np.matmul(self.Pk_bar, self.Hk.T))+self.Rk)))
        self.xk = self.xk_bar + np.matmul(K_gain, (self.zk - np.matmul(self.Hk, self.xk_bar)))
        self.Pk = np.matmul((np.eye(self.Hk.shape[0]) - np.matmul(K_gain, self.Hk)), self.Pk_bar)
        return self.xk, self.Pk
