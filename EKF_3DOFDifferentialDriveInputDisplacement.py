from GFLocalization import *
from EKF import *
from DR_3DOFDifferentialDrive import *
from DifferentialDriveSimulatedRobot import *
from Pose import Pose3D

class EKF_3DOFDifferentialDriveInputDisplacement(GFLocalization, DR_3DOFDifferentialDrive, EKF):
    """
    This class implements an EKF localization filter for a 3 DOF Diffenteial Drive using an input displacement motion model incorporating
    yaw measurements from the compass sensor.
    It inherits from :class:`GFLocalization.GFLocalization` to implement a localization filter, from the :class:`DR_3DOFDifferentialDrive.DR_3DOFDifferentialDrive` class and, finally, it inherits from
    :class:`EKF.EKF` to use the EKF Gaussian filter implementation for the localization.
    """
    def __init__(self, kSteps, robot, *args):
        """
        Constructor. Creates the list of  :class:`IndexStruct.IndexStruct` instances which is required for the automated plotting of the results.
        Then it defines the inital stawe vecto mean and covariance matrix and initializes the ancestor classes.

        :param kSteps: number of iterations of the localization loop
        :param robot: simulated robot object
        :param args: arguments to be passed to the base class constructor
        """

        self.dt = 0.1  # dt is the sampling time at which we iterate the KF
        x0 = np.zeros((3, 1))  # initial state x0=[x y z psi u v w r]^T
        P0 = np.zeros((3, 3))  # initial covariance

        # this is required for plotting
        index = [IndexStruct("x", 0, None), IndexStruct("y", 1, None), IndexStruct("z", 2, 0), IndexStruct("yaw", 3, 1)]

        self.t_1 = 0
        self.t = 0
        self.Dt = self.t - self.t_1
        super().__init__(index, kSteps, robot, x0, P0, *args)

    def f(self, xk_1: Pose3D, uk):

        # TODO: To be completed by the student
        # -- Parameters initialization --
        xk_1: Pose3D = Pose3D(xk_1)

        # Compute velocities
        turns_L = uk[0] / self.robot.pulse_x_wheelTurns  # number of left wheel turns
        turns_R = uk[1] / self.robot.pulse_x_wheelTurns  # number of right wheel turns

        #Angular displacement of each wheel
        delta_sL = 2 * np.pi * self.wheelRadius * turns_L  # distance traveled by left wheel
        delta_sR = 2 * np.pi * self.wheelRadius * turns_R  # distance traveled by right wheel

        # Linear velocities of each wheel
        vL = delta_sL / self.dt  # linear velocity of left wheel
        vR = delta_sR /self.dt  # linear velocity of right wheel    

        V = (vR + vL) / 2  # linear velocity of the robot
        omega = (vR - vL) / self.wheelBase  # angular velocity of the robot
        # Debug
        #print(f"V: {V}, omega: {omega}")

        self.uk = np.array([V, [0], omega])  # input vector u_k=[V~0~omega]^T
        
        xk_bar = xk_1.oplus(self.uk*self.dt) # eta update

        return xk_bar

    def Jfx(self, xk_1 : Pose3D):
        # TODO: To be completed by the student

        J = xk_1.J_1oplus(self.uk*self.dt)

        return J

    def Jfw(self, xk_1 : Pose3D):
        # TODO: To be completed by the student
        J = xk_1.J_2oplus()
        return J

    def GetInput(self):
        """

        :return: uk,Qk
        """
        # TODO: To be completed by the student
        uk, Qk = self.robot.ReadEncoders()
        return uk, Qk

    # MAX
    def h(self, xk):  #:hm(self, xk):
        # TODO: To be completed by the student
        return np.array([[wrap_angle(float(xk[2, 0]))]])

    def GetMeasurements(self):  # override the observation model
        """

        :return: zk, Rk, Hk, Vk
        """
        # TODO: To be completed by the student
        zk_meas, Rk = self.robot.ReadCompass()  # returns [[yaw_meas]], R
        zk = np.array([[wrap_angle(float(zk_meas[0, 0]))]])
        Hk = np.array([[0,0,1]])
        Vk = np.array([[1]])
        
        if self.k % self.robot.yaw_reading_frequency == 0:
            return zk, Rk, Hk, Vk
        return None, None, None, None

    # def h(self, x: Pose3D) -> Pose3D:  #:hm(self, xk):
    #     # observation model 
    #     # TODO: To be completed by the student
    #     yaw = self.robot.ReadCompass(x)[0]
    #     yaw_noise = self.robot.ReadCompass(x)[2]
    #     yaw = np.array(
    #         [[wrap_angle(yaw)]]
    #     )

    #     return yaw, yaw_noise  # return the expected observations

    # def GetMeasurements(self):  # override the observation model
    #     """
    #     :return: zk, Rk, Hk, Vk
    #     """
    #     # TODO: To be completed by the student
    #     # zk = self.h(self.xk_bar)[0] + self.h(self.xk_bar)[1]    # z = yaw + v
    #     zk = wrap_angle(self.h(self.robot.xsk)[0] + self.h(self.robot.xsk)[1])    # z = yaw + v
        
    #     Hk = np.array([[0, 0, 1]])         # Jacobian of h respect to x
    #     Vk = np.array([[1]])               # Jacobian of h respecto to v
    #     Rk = self.robot.ReadCompass()[1] # Only noise in yaw readings

    #     # Frequency synchronization
    #     if self.k % self.robot.yaw_reading_frequency == 0:
    #         return zk, Rk, Hk, Vk
    #     else: 
    #         return None, None, None, None
        
if __name__ == '__main__':

    """M = [CartesianFeature(np.array([[-40, 5]]).T),
           CartesianFeature(np.array([[-5, 40]]).T),
           CartesianFeature(np.array([[-5, 25]]).T),
           CartesianFeature(np.array([[-3, 50]]).T),
           CartesianFeature(np.array([[-20, 3]]).T),
           CartesianFeature(np.array([[40,-40]]).T)]  # feature map. Position of 2 point features in the world frame.
"""
    M = M = [(np.array([[-40, 5]]).T),
           (np.array([[-5, 40]]).T),
           (np.array([[-5, 25]]).T),
           (np.array([[-3, 50]]).T),
           (np.array([[-20, 3]]).T),
           (np.array([[40,-40]]).T)]
    xs0 = np.zeros((6,1))  # initial simulated robot pose

    robot = DifferentialDriveSimulatedRobot(xs0, M)  # instantiate the simulated robot object
    kSteps = 10000

    xs0 = np.zeros((6, 1))  # initial simulated robot pose
    index = [IndexStruct("x", 0, None), IndexStruct("y", 1, None), IndexStruct("yaw", 2, 1)]

    x0 = Pose3D(np.zeros((3, 1)))
    P0 = np.zeros((3, 3))

    dd_robot = EKF_3DOFDifferentialDriveInputDisplacement(kSteps,robot)  # initialize robot and KF
    dd_robot.LocalizationLoop(x0, P0, np.array([[0.5, 0.03]]).T)

    exit(0)