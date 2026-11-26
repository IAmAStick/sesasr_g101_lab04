"""ROS 2 EKF localization node implementing Lab 04 Task 2 sensor fusion."""

import math
import numpy as np
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu
from landmark_msgs.msg import LandmarkArray
from geometry_msgs.msg import Quaternion

from lab04_pkg.ekf_models import (
    RobotEKF,
    eval_hx,
    eval_Ht,
    eval_hx_odom,
    eval_Ht_odom,
    eval_hx_imu,
    eval_Ht_imu,
    residual_vector,
)


def euler_to_quaternion(yaw):
    """Create a quaternion for planar robot yaw (radians)."""
    q = Quaternion()
    q.x = 0.0
    q.y = 0.0
    q.z = math.sin(yaw / 2.0)
    q.w = math.cos(yaw / 2.0)
    return q


class EKFNode(Node):
    def __init__(self):
        super().__init__('ekf_node')

        # Landmarks from the lab sheet, in the same global 2D frame as /ekf.
        self.landmarks = {
            11: (-1.1, -1.1), 12: (-1.1, 0.0), 13: (-1.1, 1.1),
            21: (0.0, -1.1), 22: (0.0, 0.0), 23: (0.0, 1.1),
            31: (1.1, -1.1), 32: (1.1, 0.0), 33: (1.1, 1.1),
        }

        # Topics configurable so the same code works in Gazebo and on robot.
        self.declare_parameter('task2_enabled', True)
        self.declare_parameter('ekf_topic', '/ekf')
        self.declare_parameter('odom_topic', '/odom')
        self.declare_parameter('landmark_topic', '/landmarks')
        self.declare_parameter('imu_topic', '/imu')
        self.declare_parameter('output_frame', 'odom')
        self.declare_parameter('base_frame', 'base_footprint')

        # Standard deviations are starting values, NOT calibrated uncertainties.
        self.declare_parameter('std_process_v', 0.03)        # m/s per 20Hz step
        self.declare_parameter('std_process_w_deg', 2.0)    # deg/s per step
        self.declare_parameter('std_odom_v', 0.05)           # m/s
        self.declare_parameter('std_odom_w_deg', 5.0)       # deg/s
        self.declare_parameter('std_imu_w_deg', 2.0)        # deg/s
        self.declare_parameter('std_landmark_r', 0.10)       # m
        self.declare_parameter('std_landmark_bearing_deg', 5.0)  # deg

        param = lambda name: self.get_parameter(name).value
        rad = np.deg2rad

        # Task 1 = [x,y,theta]; Task 2 = [x,y,theta,v,omega].
        self.task2_enabled = bool(param('task2_enabled'))
        self.ekf = RobotEKF(dim_x=5 if self.task2_enabled else 3, dim_u=2)
        if self.task2_enabled:
            self.ekf.Sigma = np.diag([
                0.1, 0.1, rad(20.0)**2, 0.10**2, rad(10.0)**2,
            ])
        self.current_u = np.zeros(2)  # Only used by the old Task 1 model.

        # M: process-noise covariance for changes in v,omega per time step.
        self.ekf.Mt = np.diag([
            float(param('std_process_v'))**2,
            rad(float(param('std_process_w_deg')))**2,
        ])
        # Q: measurement covariances. Different measurement types get their own Q.
        self.Qt_landmark = np.diag([
            float(param('std_landmark_r'))**2,
            rad(float(param('std_landmark_bearing_deg')))**2,
        ])
        self.Qt_odom = np.diag([
            float(param('std_odom_v'))**2,
            rad(float(param('std_odom_w_deg')))**2,
        ])
        self.Qt_imu = np.array([[
            rad(float(param('std_imu_w_deg')))**2,
        ]])

        self.dt = 0.05  # Task 2: predict at 20 Hz.

        self.odom_sub = self.create_subscription(
            Odometry, str(param('odom_topic')), self.odom_callback, 10)
        self.landmark_sub = self.create_subscription(
            LandmarkArray, str(param('landmark_topic')), self.landmark_callback, 10)
        self.imu_sub = None
        if self.task2_enabled:
            self.imu_sub = self.create_subscription(
                Imu, str(param('imu_topic')), self.imu_callback, 10)
        self.ekf_pub = self.create_publisher(
            Odometry, str(param('ekf_topic')), 10)
        self.timer = self.create_timer(self.dt, self.timer_predict_callback)

        mode = 'Task 2 (5D, odom+IMU+landmarks)' if self.task2_enabled else 'Task 1 (3D, landmarks)'
        self.get_logger().info(f'EKF started in {mode} mode')

    def odom_callback(self, msg: Odometry):
        """Correct v and omega using wheel-odometry data (not prediction input)."""
        z = np.array([msg.twist.twist.linear.x, msg.twist.twist.angular.z])
        if not np.all(np.isfinite(z)):
            return
        if not self.task2_enabled:
            self.current_u = z
            return
        self.ekf.update(
            z=z,
            eval_hx=eval_hx_odom,
            eval_Ht=eval_Ht_odom,
            Qt=self.Qt_odom,
            Ht_args=(self.ekf.mu,),
            hx_args=(self.ekf.mu,),
            residual=residual_vector,
        )

    def imu_callback(self, msg: Imu):
        """Correct only omega using the IMU's z-axis angular velocity."""
        if not math.isfinite(msg.angular_velocity.z):
            return
        z = np.array([msg.angular_velocity.z])  # rad/s
        self.ekf.update(
            z=z,
            eval_hx=eval_hx_imu,
            eval_Ht=eval_Ht_imu,
            Qt=self.Qt_imu,
            Ht_args=(self.ekf.mu,),
            hx_args=(self.ekf.mu,),
            residual=residual_vector,
        )

    def timer_predict_callback(self):
        """Predict position using the EKF's own v and omega states at 20 Hz."""
        if self.task2_enabled:
            self.ekf.predict(g_extra_args=(self.dt,))
        else:
            self.ekf.predict(u=self.current_u, g_extra_args=(self.dt,))
        self.publish_ekf()

    def landmark_callback(self, msg: LandmarkArray):
        """Correct x,y,theta for every known landmark in a detected array."""
        updated = False
        for lm in msg.landmarks:
            if lm.id not in self.landmarks:
                continue
            z = np.array([lm.range, lm.bearing])
            if not np.all(np.isfinite(z)):
                continue
            landmark_pos = self.landmarks[lm.id]
            self.ekf.update(
                z=z,
                eval_hx=eval_hx,
                eval_Ht=eval_Ht,
                Qt=self.Qt_landmark,
                Ht_args=(self.ekf.mu, landmark_pos),
                hx_args=(self.ekf.mu, landmark_pos),
                # Default residual_landmark wraps the bearing innovation.
            )
            updated = True

        # Task 1/2 requires publishing once all observed landmarks are applied.
        if updated:
            self.publish_ekf()

    def publish_ekf(self):
        """Publish the five-state estimate and its pose/twist covariances."""
        msg = Odometry()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.get_parameter('output_frame').value
        msg.child_frame_id = self.get_parameter('base_frame').value

        msg.pose.pose.position.x = float(self.ekf.mu[0])
        msg.pose.pose.position.y = float(self.ekf.mu[1])
        msg.pose.pose.position.z = 0.0
        msg.pose.pose.orientation = euler_to_quaternion(float(self.ekf.mu[2]))

        # Task 2: estimated velocities are also published on /ekf.
        if self.task2_enabled:
            msg.twist.twist.linear.x = float(self.ekf.mu[3])
            msg.twist.twist.angular.z = float(self.ekf.mu[4])

        # ROS pose fields: x,y,z,roll,pitch,yaw; our state: x,y,yaw,v,w.
        pose_cov = np.zeros((6, 6))
        pose_cov[2, 2] = 1e6     # z is not estimated
        pose_cov[3, 3] = 1e6     # roll is not estimated
        pose_cov[4, 4] = 1e6     # pitch is not estimated
        pose_indices = [0, 1, 5]
        pose_cov[np.ix_(pose_indices, pose_indices)] = self.ekf.Sigma[:3, :3]
        msg.pose.covariance = pose_cov.ravel().tolist()

        # ROS twist fields: linear_x,linear_y,linear_z,angular_x,angular_y,angular_z.
        twist_cov = np.zeros((6, 6))
        for i in (1, 2, 3, 4):
            twist_cov[i, i] = 1e6
        twist_indices = [0, 5]
        if self.task2_enabled:
            twist_cov[np.ix_(twist_indices, twist_indices)] = self.ekf.Sigma[3:5, 3:5]
        else:
            twist_cov[0, 0] = twist_cov[5, 5] = 1e6
        msg.twist.covariance = twist_cov.ravel().tolist()

        self.ekf_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = EKFNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
