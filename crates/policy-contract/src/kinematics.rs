use crate::Joints;
use nalgebra::{Isometry3, Matrix3, Translation3, UnitQuaternion, Vector3};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_8, PI};

struct DhLink {
    d: f64,
    a: f64,
    alpha: f64,
}

/// The `UR12e`'s published, not calibrated, DH parameters, on the assumption that the policy's
/// training simulation used them too. They must agree with `ur_description`'s
/// `config/ur12e/default_kinematics.yaml`, which gives them as URDF joint origins; they are not
/// read from there so that passing the robot's calibration to its bringup cannot change them.
const UR12E: [DhLink; 6] = [
    DhLink {
        d: 0.1807,
        a: 0.0,
        alpha: FRAC_PI_2,
    },
    DhLink {
        d: 0.0,
        a: -0.6127,
        alpha: 0.0,
    },
    DhLink {
        d: 0.0,
        a: -0.57155,
        alpha: 0.0,
    },
    DhLink {
        d: 0.17415,
        a: 0.0,
        alpha: FRAC_PI_2,
    },
    DhLink {
        d: 0.11985,
        a: 0.0,
        alpha: -FRAC_PI_2,
    },
    DhLink {
        d: 0.11655,
        a: 0.0,
        alpha: 0.0,
    },
];

/// Reality Check mounts the tool assembly (bracket, wrist camera and gripper) turned 7π/8 about
/// tool0 +z, as `robot/gripper.urdf.xacro` mounts the bracket on the real arm (its CAD at
/// `rpy="0 0 7π/8"`, the dowel hole on tool0 -y). The policy therefore gets the arm's raw joints.
const MOUNT_TWIST: f64 = 7.0 * FRAC_PI_8;
/// tool0 to the palm along the approach: the 24.4 mm bracket, the 7 mm Robotiq coupling and
/// 100 mm to the palm, Reality Check's `gripperframe` site.
const PALM_DISTANCE: f64 = 0.1314;
/// The palm's +y, the finger opening axis, is the gripper's x; its +z is the approach.
const PALM_TWIST: f64 = -FRAC_PI_2;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PalmPose {
    pub position: [f64; 3],
    /// `w, x, y, z`, signed as `MuJoCo`'s `mju_mat2Quat` signs it.
    pub orientation: [f64; 4],
}

/// The palm's pose in `base_link`, which is the DH base (`base`) turned 180° about z:
/// `tool0(q) · Rz(7π/8) · T(0, 0, 0.1314) · Rz(−π/2)`, Reality Check's `gripperframe`.
#[must_use]
pub fn palm_pose(joints: &Joints) -> PalmPose {
    PalmPose::new(&(tool0_pose(joints) * tool0_to_palm()))
}

fn tool0_to_palm() -> Isometry3<f64> {
    Isometry3::rotation(Vector3::z() * MOUNT_TWIST)
        * Isometry3::translation(0.0, 0.0, PALM_DISTANCE)
        * Isometry3::rotation(Vector3::z() * PALM_TWIST)
}

impl PalmPose {
    fn new(palm: &Isometry3<f64>) -> Self {
        let position = palm.translation.vector;
        Self {
            position: [position.x, position.y, position.z],
            orientation: mat2quat(palm.rotation.to_rotation_matrix().matrix()),
        }
    }
}

/// `MuJoCo`'s `mju_mat2Quat`, branch for branch, so that the quaternion's sign matches the
/// simulator's: `w` is positive when the trace is, otherwise the component for the largest
/// diagonal element is.
fn mat2quat(m: &Matrix3<f64>) -> [f64; 4] {
    let q = if m[(0, 0)] + m[(1, 1)] + m[(2, 2)] > 0.0 {
        let w = 0.5 * (1.0 + m[(0, 0)] + m[(1, 1)] + m[(2, 2)]).sqrt();
        [
            w,
            0.25 * (m[(2, 1)] - m[(1, 2)]) / w,
            0.25 * (m[(0, 2)] - m[(2, 0)]) / w,
            0.25 * (m[(1, 0)] - m[(0, 1)]) / w,
        ]
    } else if m[(0, 0)] > m[(1, 1)] && m[(0, 0)] > m[(2, 2)] {
        let x = 0.5 * (1.0 + m[(0, 0)] - m[(1, 1)] - m[(2, 2)]).sqrt();
        [
            0.25 * (m[(2, 1)] - m[(1, 2)]) / x,
            x,
            0.25 * (m[(0, 1)] + m[(1, 0)]) / x,
            0.25 * (m[(0, 2)] + m[(2, 0)]) / x,
        ]
    } else if m[(1, 1)] > m[(2, 2)] {
        let y = 0.5 * (1.0 - m[(0, 0)] + m[(1, 1)] - m[(2, 2)]).sqrt();
        [
            0.25 * (m[(0, 2)] - m[(2, 0)]) / y,
            0.25 * (m[(0, 1)] + m[(1, 0)]) / y,
            y,
            0.25 * (m[(1, 2)] + m[(2, 1)]) / y,
        ]
    } else {
        let z = 0.5 * (1.0 - m[(0, 0)] - m[(1, 1)] + m[(2, 2)]).sqrt();
        [
            0.25 * (m[(1, 0)] - m[(0, 1)]) / z,
            0.25 * (m[(0, 2)] + m[(2, 0)]) / z,
            0.25 * (m[(1, 2)] + m[(2, 1)]) / z,
            z,
        ]
    };
    let norm = q.iter().map(|c| c * c).sum::<f64>().sqrt();
    q.map(|c| c / norm)
}

fn tool0_pose(joints: &Joints) -> Isometry3<f64> {
    let base_link_to_base = Isometry3::from_parts(
        Translation3::identity(),
        UnitQuaternion::from_axis_angle(&Vector3::z_axis(), PI),
    );
    UR12E
        .iter()
        .zip(joints)
        .fold(base_link_to_base, |pose, (link, &theta)| {
            pose * dh_transform(link, theta)
        })
}

fn dh_transform(link: &DhLink, theta: f64) -> Isometry3<f64> {
    let translation = Translation3::new(link.a * theta.cos(), link.a * theta.sin(), link.d);
    let rotation = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), theta)
        * UnitQuaternion::from_axis_angle(&Vector3::x_axis(), link.alpha);
    Isometry3::from_parts(translation, rotation)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ARM_JOINTS;
    use approx::assert_abs_diff_eq;
    use nalgebra::{Matrix4, Quaternion, Rotation3, Unit, Vector4};
    use roxmltree::{Document, Node};
    use std::{f64::consts::FRAC_1_SQRT_2, process::Command, sync::LazyLock};
    use test_case::test_case;

    static ARM_URDF: LazyLock<Document<'static>> = LazyLock::new(|| {
        Document::parse(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../robot/urdf/ur12e.urdf"
        )))
        .unwrap()
    });

    /// The real arm's start pose, `policy-runner`'s `START_POSE`.
    const START_POSE: Joints = [
        -2.932_028,
        -1.278_959,
        -2.076_159,
        -1.365_526,
        1.570_474,
        0.615_173_307,
    ];

    /// References computed outside this crate: `ur12e.urdf`'s joint chain to tool0, then
    /// `Rz(7π/8) · T(0, 0, 0.1314) · Rz(−π/2)`, and the quaternion from `mujoco.mju_mat2Quat`.
    #[test_case(START_POSE, [0.525_392_450_107, -0.066_382_726_109, 0.397_447_077_665], [-0.003_997_024_467, 0.006_454_020_676, 0.999_970_641_271, -0.001_042_117_77]; "start pose")]
    #[test_case([0.0; 6], [1.18425, 0.4221, 0.06085], [-0.392_847_479_153, 0.392_847_479_234, 0.587_937_801_27, 0.587_937_801_149]; "zeros")]
    #[test_case([0.2, -1.1, 1.3, -0.9, -1.5, 0.4], [0.673_560_536_981, 0.332_125_508_264, 0.362_193_317_041], [-0.422_565_120_057, -0.072_313_008_731, 0.903_367_469_723, -0.011_694_559_675]; "other")]
    fn simulator_palm_fixture(joints: Joints, xyz: [f64; 3], wxyz: [f64; 4]) {
        let pose = palm_pose(&joints);
        assert_abs_diff_eq!(
            Vector3::from(pose.position),
            Vector3::from(xyz),
            epsilon = 1e-9
        );
        // Sign included: the quaternion must be MuJoCo's, not merely the same rotation.
        assert_abs_diff_eq!(
            Vector4::from(pose.orientation),
            Vector4::from(wxyz),
            epsilon = 1e-9
        );
    }

    /// `tool0(q) · Rz(7π/8) · T(0, 0, 0.1314) · Rz(−π/2)` written out as matrices, with tool0 from
    /// the URDF rather than the DH table.
    #[test_case(START_POSE)]
    #[test_case([0.0; 6])]
    #[test_case([1.0, -1.2, 2.0, -0.5, -1.0, 2.5])]
    #[test_case([-2.8, 0.4, -2.6, 3.1, 0.3, -4.0])]
    fn palm_is_the_mount_formula(joints: Joints) {
        let rz = |a: f64| {
            Matrix4::new(
                a.cos(),
                -a.sin(),
                0.0,
                0.0,
                a.sin(),
                a.cos(),
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
            )
        };
        let mut lift = Matrix4::identity();
        lift[(2, 3)] = 0.1314;
        let tool0 = urdf_pose(&ARM_URDF, "base_link", "tool0", &joints)
            .unwrap()
            .to_homogeneous();
        let expected = tool0 * rz(7.0 * PI / 8.0) * lift * rz(-PI / 2.0);

        let pose = palm_pose(&joints);
        let actual = Isometry3::from_parts(
            Vector3::from(pose.position).into(),
            UnitQuaternion::from_quaternion(Quaternion::new(
                pose.orientation[0],
                pose.orientation[1],
                pose.orientation[2],
                pose.orientation[3],
            )),
        );
        assert_abs_diff_eq!(actual.to_homogeneous(), expected, epsilon = 1e-6);
    }

    /// Spot checks of `mju_mat2Quat`'s signs: `w` positive while the trace is, otherwise the
    /// component for the largest diagonal element.
    #[test_case(Vector3::z(), 0.0, [1.0, 0.0, 0.0, 0.0])]
    #[test_case(Vector3::z(), PI, [0.0, 0.0, 0.0, 1.0])]
    #[test_case(Vector3::z(), -PI, [0.0, 0.0, 0.0, 1.0])]
    #[test_case(Vector3::x(), -PI, [0.0, 1.0, 0.0, 0.0])]
    #[test_case(-Vector3::y(), PI, [0.0, 0.0, 1.0, 0.0])]
    #[test_case(Vector3::z(), -FRAC_PI_2, [FRAC_1_SQRT_2, 0.0, 0.0, -FRAC_1_SQRT_2])]
    fn mat2quat_signs(axis: Vector3<f64>, angle: f64, wxyz: [f64; 4]) {
        let rotation = Rotation3::from_axis_angle(&Unit::new_normalize(axis), angle);
        assert_abs_diff_eq!(
            Vector4::from(mat2quat(rotation.matrix())),
            Vector4::from(wxyz),
            epsilon = 1e-12
        );
    }

    /// Whatever the sign, `mat2quat` gives the same rotation as nalgebra.
    #[test]
    fn mat2quat_is_the_rotation() {
        for sample in 0..2000 {
            let t = f64::from(sample);
            let axis = Vector3::new((t * 0.37).sin(), (t * 0.61).cos(), (t * 0.13).sin() + 0.1);
            let rotation =
                Rotation3::from_axis_angle(&Unit::new_normalize(axis), t.mul_add(0.011, -11.0));
            let wxyz = mat2quat(rotation.matrix());
            let quaternion = UnitQuaternion::from_quaternion(Quaternion::new(
                wxyz[0], wxyz[1], wxyz[2], wxyz[3],
            ));
            assert_abs_diff_eq!(
                quaternion.to_rotation_matrix().matrix(),
                rotation.matrix(),
                epsilon = 1e-9
            );
        }
    }

    /// What launch.xml gives `robot_state_publisher`, which needs `robotiq_description` sourced.
    static GRIPPER_URDF: LazyLock<Document<'static>> = LazyLock::new(|| {
        let xacro = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../robot/gripper.urdf.xacro"
        );
        let output = Command::new("xacro").arg(xacro).output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        Document::parse(String::from_utf8(output.stdout).unwrap().leak()).unwrap()
    });

    fn gripper_pose(link: &str) -> Isometry3<f64> {
        urdf_pose(&GRIPPER_URDF, "tool0", link, &[0.0; 6]).unwrap()
    }

    /// `link`'s pose in `root`, by composing the URDF's joints down to it.
    fn urdf_pose(
        urdf: &Document<'_>,
        root: &str,
        link: &str,
        joints: &Joints,
    ) -> Option<Isometry3<f64>> {
        if link == root {
            return Some(Isometry3::identity());
        }
        let joint = urdf.root_element().children().find(|n| {
            n.has_tag_name("joint")
                && child_element(*n, "child").and_then(|c| c.attribute("link")) == Some(link)
        })?;
        let parent = child_element(joint, "parent")?.attribute("link")?;
        let origin = child_element(joint, "origin")?;
        let rpy = vector(origin, "rpy")?;
        let joint_to_parent = Isometry3::from_parts(
            vector(origin, "xyz")?.into(),
            UnitQuaternion::from_euler_angles(rpy.x, rpy.y, rpy.z),
        );
        let motion = match joint.attribute("type")? {
            "fixed" => UnitQuaternion::identity(),
            "revolute" => {
                let name = joint.attribute("name")?;
                let index = ARM_JOINTS.iter().position(|&j| j == name)?;
                let axis = Unit::new_normalize(vector(child_element(joint, "axis")?, "xyz")?);
                UnitQuaternion::from_axis_angle(&axis, joints[index])
            }
            other => panic!("joint type {other}"),
        };
        Some(urdf_pose(urdf, root, parent, joints)? * joint_to_parent * motion)
    }

    fn child_element<'a, 'input>(node: Node<'a, 'input>, tag: &str) -> Option<Node<'a, 'input>> {
        node.children().find(|n| n.has_tag_name(tag))
    }

    fn vector(node: Node<'_, '_>, attribute: &str) -> Option<Vector3<f64>> {
        let values: Vec<f64> = node
            .attribute(attribute)?
            .split_whitespace()
            .map(|v| v.parse().ok())
            .collect::<Option<_>>()?;
        Some(Vector3::from_column_slice(&values))
    }

    #[test_case([0.0; 6])]
    #[test_case([-0.2, -0.6, 1.15, -3.6, 1.6, 0.0])]
    #[test_case([1.0, -1.2, 2.0, -0.5, -1.0, 2.5])]
    #[test_case([-2.8, 0.4, -2.6, 3.1, 0.3, -4.0])]
    fn dh_matches_urdf(joints: Joints) {
        let dh = tool0_pose(&joints);
        let urdf = urdf_pose(&ARM_URDF, "base_link", "tool0", &joints).unwrap();

        assert_abs_diff_eq!(dh.to_homogeneous(), urdf.to_homogeneous(), epsilon = 1e-6);
    }

    /// The real arm's URDF agrees: its bracket face is turned −π/8 and Robotiq's macro turns the
    /// gripper a further π/2, so the palm is 107 mm (7 mm coupling and 100 mm) straight out of
    /// `robotiq_140_base_link`, unturned.
    #[test]
    fn palm_matches_gripper_urdf() {
        let gripper = gripper_pose("robotiq_140_base_link");

        let palm_in_gripper = gripper.inverse() * tool0_to_palm();

        assert_abs_diff_eq!(
            palm_in_gripper.to_homogeneous(),
            Isometry3::translation(0.0, 0.0, 0.107).to_homogeneous(),
            epsilon = 1e-9
        );
    }
}
