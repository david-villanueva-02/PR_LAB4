from SimulatedRobot import *
from IndexStruct import *
from Pose import Pose3D
import scipy
from roboticstoolbox.mobile.Animations import *
import numpy as np
from numpy.random import normal
from AuxiliarFunctions import wrap_angle


class DifferentialDriveSimulatedRobot(SimulatedRobot):
    """
    This class implements a simulated differential drive robot. It inherits from the :class:`SimulatedRobot` class and
    overrides some of its methods to define the differential drive robot motion model.
    """
    def __init__(self, xs0: Pose3D, map=[],*args):
        """
        :param xs0: initial simulated robot state :math:`\\mathbf{x_{s_0}}=[^Nx{_{s_0}}~^Ny{_{s_0}}~^N\psi{_{s_0}}~]^T` used to initialize the  motion model
        :param map: feature map of the environment :math:`M=[^Nx_{F_1},...,^Nx_{F_{nf}}]`

        Initializes the simulated differential drive robot. Overrides some of the object attributes of the parent class :class:`SimulatedRobot` to define the differential drive robot motion model:

        * **Qsk** : Object attribute containing Covariance of the simulation motion model noise.

        .. math::
            Q_k=\\begin{bmatrix}\\sigma_{\\dot u}^2 & 0 & 0\\\\
            0 & \\sigma_{\\dot v}^2 & 0 \\\\
            0 & 0 & \\sigma_{\\dot r}^2 \\\\
            \\end{bmatrix}
            :label: eq:Qsk

        * **usk** : Object attribute containing the simulated input to the motion model containing the forward velocity :math:`u_k` and the angular velocity :math:`r_k`

        .. math::
            \\bf{u_k}=\\begin{bmatrix}u_k & r_k\\end{bmatrix}^T
            :label: eq:usk

        * **xsk** : Object attribute containing the current simulated robot state

        .. math::
            x_k=\\begin{bmatrix}{^N}x_k & {^N}y_k & {^N}\\theta_k & {^B}u_k & {^B}v_k & {^B}r_k\\end{bmatrix}^T
            :label: eq:xsk

        where :math:`{^N}x_k`, :math:`{^N}y_k` and :math:`{^N}\\theta_k` are the robot position and orientation in the world N-Frame, and :math:`{^B}u_k`, :math:`{^B}v_k` and :math:`{^B}r_k` are the robot linear and angular velocities in the robot B-Frame.

        * **zsk** : Object attribute containing :math:`z_{s_k}=[n_L~n_R]^T` observation vector containing number of pulses read from the left and right wheel encoders.
        * **Rsk** : Object attribute containing :math:`R_{s_k}=diag(\\sigma_L^2,\\sigma_R^2)` covariance matrix of the noise of the read pulses`.
        * **wheelBase** : Object attribute containing the distance between the wheels of the robot (:math:`w=0.5` m)
        * **wheelRadius** : Object attribute containing the radius of the wheels of the robot (:math:`R=0.1` m)
        * **pulses_x_wheelTurn** : Object attribute containing the number of pulses per wheel turn (:math:`pulseXwheelTurn=1024` pulses)
        * **Polar2D_max_range** : Object attribute containing the maximum Polar2D range (:math:`Polar2D_max_range=50` m) at which the robot can detect features.
        * **Polar2D\_feature\_reading\_frequency** : Object attribute containing the frequency of Polar2D feature readings (50 tics -sample times-)
        * **Rfp** : Object attribute containing the covariance of the simulated Polar2D feature noise (:math:`R_{fp}=diag(\\sigma_{\\rho}^2,\\sigma_{\\phi}^2)`)

        Check the parent class :class:`prpy.SimulatedRobot` to know the rest of the object attributes.
        """
        super().__init__(xs0, map,*args) # call the parent class constructor

        # Initialize the motion model noise
        self.Qsk = np.diag(np.array([0.1 ** 2, 0.01 ** 2, np.deg2rad(1) ** 2]))  # simulated acceleration noise
        # self.Qsk = np.diag(np.array([1.1 ** 5, 0.1 ** 5, np.deg2rad(1) ** 2]))  # simulated acceleration noise
        self.usk = np.zeros((3, 1))  # simulated input to the motion model # ERROR?

        # Inititalize the robot parameters
        self.wheelBase = 0.5  # distance between the wheels
        self.wheelRadius = 0.1  # radius of the wheels
        self.pulse_x_wheelTurns = 1024  # number of pulses per wheel turn

        # Initialize the sensor simulation
        # self.encoder_reading_frequency = 1  # frequency of encoder readings
        self.encoder_reading_frequency = 1  # frequency of encoder readings
        self.Re= np.diag(np.array([22 ** 2, 22 ** 2]))  # covariance of simulated wheel encoder noise

        self.Polar2D_feature_reading_frequency = 50  # frequency of Polar2D feature readings
        self.Polar2D_max_range = 50  # maximum Polar2D range, used to simulate the field of view
        self.Rfp = np.diag(np.array([1 ** 2, np.deg2rad(5) ** 2]))  # covariance of simulated Polar2D feature noise

        self.xy_feature_reading_frequency = 50  # frequency of XY feature readings
        self.xy_max_range = 50  # maximum XY range, used to simulate the field of view

        self.yaw_reading_frequency = 10  # frequency of Yaw readings
        self.v_yaw_std = np.deg2rad(5)  # std deviation of simulated heading noise

        # -- Undeclared parameters --
        self.noise_acc_sigmas = np.sqrt(np.diag(self.Qsk)).reshape(-1, 1)     # 3x1 matrix of noise squared sigmas for acceleration
        self.noise_encoder_sigmas = np.sqrt(np.diag(self.Re)).reshape(-1, 1)  # 2x1 matrix of noise squared sigmas for encoder readings

        # K values for velocity gain
        k1, k2, k3 = 0.5, 0.5, 0.5
        self.K_gain = np.array([k1, k2, k3]).reshape(-1, 1)

        # Number of pulses for each wheel
        self.zsk: np.ndarray = np.array([[0.0], [0.0]]) # Object attribute contining the current simulated robot state

        # R matrix for yaw noise
        self.R_yaw: np.ndarray = np.array([[self.v_yaw_std ** 2]])


    def fs(self, xsk_1: np.ndarray, usk) -> Pose3D:  # input velocity motion model with velocity noise
        """ Motion model used to simulate the robot motion. Computes the current robot state :math:`x_k` given the previous robot state :math:`x_{k-1}` and the input :math:`u_k`:

        .. math::
            \\eta_{s_{k-1}}&=\\begin{bmatrix}x_{s_{k-1}} & y_{s_{k-1}} & \\theta_{s_{k-1}}\\end{bmatrix}^T\\\\
            \\nu_{s_{k-1}}&=\\begin{bmatrix} u_{s_{k-1}} &  v_{s_{k-1}} & r_{s_{k-1}}\\end{bmatrix}^T\\\\
            x_{s_{k-1}}&=\\begin{bmatrix}\\eta_{s_{k-1}}^T & \\nu_{s_{k-1}}^T\\end{bmatrix}^T\\\\
            u_{s_k}&=\\nu_{d}=\\begin{bmatrix} u_d& r_d\\end{bmatrix}^T\\\\
            w_{s_k}&=\\dot \\nu_{s_k}\\\\
            x_{s_k}&=f_s(x_{s_{k-1}},u_{s_k},w_{s_k}) \\\\
            &=\\begin{bmatrix}
            \\eta_{s_{k-1}} \\oplus (\\nu_{s_{k-1}}\\Delta t + \\frac{1}{2} w_{s_k}) \\\\
            \\nu_{s_{k-1}}+K(\\nu_{d}-\\nu_{s_{k-1}}) + w_{s_k} \\Delta t
            \\end{bmatrix} \\quad;\\quad K=diag(k_1,k_2,k_3) \\quad k_i>0\\\\
            :label: eq:fs

        Where :math:`\\eta_{s_{k-1}}` is the previous 3 DOF robot pose (x,y,yaw) and :math:`\\nu_{s_{k-1}}` is the previous robot velocity (velocity in the direction of x and y B-Frame axis of the robot and the angular velocity).
        :math:`u_{s_k}` is the input to the motion model contaning the desired robot velocity in the x direction (:math:`u_d`) and the desired angular velocity around the z axis (:math:`r_d`).
        :math:`w_{s_k}` is the motion model noise representing an acceleration perturbation in the robot axis. The :math:`w_{s_k}` acceleration is the responsible for the slight velocity variation in the simulated robot motion.
        :math:`K` is a diagonal matrix containing the gains used to drive the simulated velocity towards the desired input velocity.

        Finally, the class updates the object attributes :math:`xsk`, :math:`xsk\_1` and  :math:`usk` to made them available for plotting purposes.

        **To be completed by the student**.

        :parameter xsk_1: previous robot state :math:`x_{s_{k-1}}=\\begin{bmatrix}\\eta_{s_{k-1}}^T & \\nu_{s_{k-1}}^T\\end{bmatrix}^T`
        :parameter usk: model input :math:`u_{s_k}=\\nu_{d}=\\begin{bmatrix} u_d& r_d\\end{bmatrix}^T`
        :return: current robot state :math:`x_{s_k}`
        """

        # TODO: to be completed by the student
        
        # -- Parameters initialization --
        eta_sk_1: Pose3D = Pose3D(xsk_1[0:3, :])
        nu_sk_1: np.ndarray = xsk_1[3:6, :]
        usk = np.array([[usk[0, 0]], [0], [usk[1, 0]]]) # Velocity decomposed in x and y axis
        
        # -- Noise --
        # Noise array for acceleration
        mu = np.zeros((3,1))
        wsk = normal(loc=mu, scale=self.noise_acc_sigmas, size=(3, 1)) # Noise sampling in each time step

        # -- Motion model -- 
        eta_sk = eta_sk_1.oplus(nu_sk_1*self.dt + wsk*self.dt**2/2) # eta update
        nu_sk = nu_sk_1 + self.K_gain*(usk - nu_sk_1) + wsk*self.dt # nu update, velocities

        # -- Reconstruction of the final state -- 
        self.xsk = np.vstack((eta_sk, nu_sk))

        if self.k % self.visualizationInterval == 0:
            self.PlotRobot()
            self.xTraj.append(self.xsk[0, 0])
            self.yTraj.append(self.xsk[1, 0])
            self.trajectory.pop(0).remove()
            self.trajectory = plt.plot(self.xTraj, self.yTraj, marker='.', color='orange', markersize=1)

        self.k += 1

        return self.xsk

    def ReadEncoders(self):
        """ Simulates the robot measurements of the left and right wheel encoders.

        **To be completed by the student**.

        :return zsk,Rsk: :math:`zk=[n_L~n_R]^T` observation vector containing number of pulses read from the left and right wheel encoders. :math:`R_{s_k}=diag(\\sigma_L^2,\\sigma_R^2)` covariance matrix of the read pulses.
        """

        # TODO: to be completed by the student
        # # Synchronization of the encoder reading
        # current_encoder_samples = int(self.dt*self.k // (1/self.encoder_reading_frequency))                      # Samples made so far
        # past_encoder_samples = int(((self.k - 1) * self.dt if self.k > 0 else 0) // (1/self.encoder_reading_frequency)) # Samples made in the previous iteration

        # if current_encoder_samples <= past_encoder_samples: # Encoder reading according to freq
        #     # If the encoder is unable to read at sample k, return past values
        #     return None, None
        
        # -- Encoder reading --

        # - Wheel velocities from forward velocity -
        # Assuming lateral velocity is zero
        velocity = self.xsk[3, 0]
        omega = self.xsk[5, 0]

        # Velocities for each wheel
        VR = velocity + (self.wheelBase/2) * omega
        VL = velocity - (self.wheelBase/2) * omega

        # - Arc traveled - since the last encoder reading
        # delta_sL = VL*(1/(self.encoder_reading_frequency))
        # delta_sR = VR*(1/(self.encoder_reading_frequency))
        delta_sL = VL*self.dt
        delta_sR = VR*self.dt

        # - Number of wheel turns -
        turns_L = delta_sL/(2*np.pi*self.wheelRadius)
        turns_R = delta_sR/(2*np.pi*self.wheelRadius)

        # - Number of pulses -
        # For each turn: /(self.encoder_reading_frequency*self.dt)
        nL = turns_L*self.pulse_x_wheelTurns
        nR = turns_R*self.pulse_x_wheelTurns

        # - Add noise -
        zsk_k = np.array([[nL], [nR]])
        zsk_k += normal(loc=np.array([[0], [0]]), scale=self.noise_encoder_sigmas)
        
        self.zsk = zsk_k # Accumulate total pulses

        # --- Covariance matrix from [nL, nL] to [v, 0, w] --
        Qk = np.zeros((3,3))
        # p = 2*np.pi*self.wheelRadius/self.pulse_x_wheelTurns
        # var_v = p**2/(4*self.dt**2)*(self.Re[0, 0] + self.Re[1,1])
        # var_w = p**2/(self.dt**2*self.wheelBase**2)*(self.Re[0, 0] + self.Re[1,1])

        # var_v = self.Re[0, 0]*(pi*self.wheelRadius/(self.pulse_x_wheelTurns*self.dt))**2 + \
        #         self.Re[1, 1]*(pi*self.wheelRadius/(self.pulse_x_wheelTurns*self.dt))**2
        # var_w = self.Re[0, 0]*(2*pi*self.wheelRadius/(self.dt*self.pulse_x_wheelTurns*self.wheelBase))**2 + \
        #         self.Re[1, 1]*(-2*pi*self.wheelRadius/(self.dt*self.pulse_x_wheelTurns*self.wheelBase))**2

        var_v = self.Re[0,0]*(np.pi*self.wheelRadius*self.encoder_reading_frequency/self.pulse_x_wheelTurns)**2 \
                + self.Re[1,1]*(np.pi*self.wheelRadius*self.encoder_reading_frequency/self.pulse_x_wheelTurns)**2
        var_w = self.Re[0,0]*(2*np.pi*self.wheelRadius*self.encoder_reading_frequency/(self.pulse_x_wheelTurns*self.wheelBase))**2 \
                + self.Re[1,1]*(-2*np.pi*self.wheelRadius*self.encoder_reading_frequency/(self.pulse_x_wheelTurns*self.wheelBase))**2

        # Build covariance matrix
        Qk[0, 0] = var_v
        Qk[2, 2] = var_w

        return self.zsk, Qk

    # MIO
    # def ReadCompass(self, x = None):
    #     """ Simulates the compass reading of the robot.

    #     :return: yaw and the covariance of its noise *R_yaw*
    #     """

    #     # TODO: to be completed by the student  
    #     # Synchronization of the encoder reading
    #     # current_encoder_samples = int(self.dt*self.k // (1/self.yaw_reading_frequency))                      # Samples made so far
    #     # past_encoder_samples = int(((self.k - 1) * self.dt if self.k > 0 else 0) // (1/self.yaw_reading_frequency)) # Samples made in the previous iteration

    #     # if current_encoder_samples <= past_encoder_samples: # Encoder reading according to freq
    #     # if self.yaw_reading_frequency % self.k != 0: # Encoder reading according to freq
    #     #     # If the encoder is unable to read at sample k, return None, Update will be skipped
    #     #     return None, None
    #     if x is None: x = self.xsk

    #     # omega = self.xsk[5, 0] # Angular velocity from the previous simulated state, last element
    #     yaw = x[2,0] # Yaw update with noise

    #     yaw_noise = normal(loc=0, scale=self.v_yaw_std)

    #     return yaw, self.R_yaw, yaw_noise
    
    #MAX
    def ReadCompass(self, x = None):
        """ Simulates the compass reading of the robot.

        :return: yaw and the covariance of its noise *R_yaw*
        """

        # TODO: to be completed by the student  
        # Synchronization of the encoder reading
        if x is None:
            x = self.xsk

        """current_encoder_samples = int(self.dt*self.k // (1/self.yaw_reading_frequency))                      # Samples made so far
        past_encoder_samples = int(((self.k - 1) * self.dt if self.k > 0 else 0) // (1/self.yaw_reading_frequency)) # Samples made in the previous iteration

        if current_encoder_samples <= past_encoder_samples: # Encoder reading according to freq
            # If the encoder is unable to read at sample k, return past values
            print("No compass reading")
            return None, None"""        
        
        #omega = x[5, 0] # Angular velocity from the previous simulated state
        yaw_true = float(x[2, 0])
        yaw_meas = wrap_angle(yaw_true + normal(loc=0, scale=self.v_yaw_std))
        
        return np.array([[yaw_meas]]), self.R_yaw
    
    def PlotRobot(self):
        """ Updates the plot of the robot at the current pose """

        self.vehicleIcon.update([self.xsk[0], self.xsk[1], self.xsk[2]])
        plt.pause(0.0000001)
        return
    
# if __name__ == "__main__":
#     # For testing purposes only
    
#     # Initial pose
#     xs0 = np.zeros((6, 1))

#     # Robot
#     test_robot = DifferentialDriveSimulatedRobot(xs0)

#     # Previous robot state
#     xsk_1 = np.array([[1], [2], [3], [4], [5], [6]])
#     # Input
#     usk = np.array([[0], [0], [0]])

#     print(test_robot.fs(xsk_1, usk))


def trajectory_8(R_circle = 7.0, v = 0.5, N_iterations = 10):
    # --- 8 trajectory ---
    
    # -- Input Parameters --
    xs0 = np.zeros((6, 1))

    # -- Circular movement --
    w = v / R_circle
    period_1 = 2*np.pi/w # 1/f

    # -- Trajectory --
    # Create the robot
    robot_8 = DifferentialDriveSimulatedRobot(xs0)

    usk_1 = np.array([[v], [w]]) # Constant input velocities
    n_iterations = int(np.ceil(period_1 / robot_8.dt)) # Minimum of iterations needed to simulate the circular movement

    xsk_1 = robot_8.xsk_1 # Initial state

    # -- Simumlate the movement -- 
    for _ in range(N_iterations):
        for _ in range(n_iterations):
            xsk = robot_8.fs(xsk_1, usk_1)  # Simulate one step
            xsk_1 = xsk  # current state becomes previous state for next iteration
            # print(f"State: {robot_8.k}")
            # print(f"Encoder readings: {robot_8.ReadEncoders()[0]}")
            # print(f"Angle: {robot_8.xsk[2, 0]}, Compass readings: {robot_8.ReadCompass()[0]}")
            # print("--------")
    
        usk_8 = np.array([[v], [-w]]) # Constant input velocities

        for _ in range(n_iterations):
            xsk = robot_8.fs(xsk_1, usk_8)  # Simulate one step
            xsk_1 = xsk  # current state becomes previous state for next iteration

            # print(f"State: {robot_8.k}")
            # print(f"Encoder readings: {robot_8.ReadEncoders()[0]}")
            # print(f"Angle: {robot_8.xsk[2, 0]}, Compass readings: {robot_8.ReadCompass()[0]}")
            # print("--------")
    input("Press Enter to continue...")

def trajectory_circle(R_circle = 7.0, v = 0.5, N_iterations = 10):
    # --- Circle trajectory ---
    
    # -- Input Parameters --
    xs0 = np.zeros((6, 1))

    # -- Circular movement --
    w = v / R_circle
    period_1 = 2*np.pi/w # 1/f

    # -- Trajectory --
    # Create the robot
    robot_circular = DifferentialDriveSimulatedRobot(xs0)

    usk_1 = np.array([[v], [w]]) # Constant input velocities
    n_iterations = int(np.ceil(period_1 / robot_circular.dt)) # Minimum of iterations needed to simulate the circular movement

    xsk_1 = robot_circular.xsk_1 # Initial state

    # -- Simumlate the movement -- 
    for _ in range(N_iterations):
        for _ in range(n_iterations):
            xsk = robot_circular.fs(xsk_1, usk_1)  # Simulate one step
            xsk_1 = xsk  # current state becomes previous state for next iteration
            # print(f"State: {robot_circular.k}")
            # print(f"Encoder readings: {robot_circular.ReadEncoders()[0]}")
            # print(f"Angle: {robot_circular.xsk[2, 0]}, Compass readings: {robot_circular.ReadCompass()[0]}")
            # print("--------")
    input("Press Enter to continue...")

if __name__ == "__main__":
    # trajectory_circle()
    trajectory_8(N_iterations=1)
    trajectory_8(N_iterations=10)
    trajectory_circle(N_iterations=1)
    trajectory_circle(N_iterations=10)