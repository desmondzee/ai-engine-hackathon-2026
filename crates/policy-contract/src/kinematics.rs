use crate::Joints;
use nalgebra::{Isometry3, Translation3, UnitQuaternion, Vector3};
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

/// The tool assembly (wrist bracket, camera and gripper) is mounted turned 7π/8 about tool0 +z, on
/// the real arm as in Reality Check's simulator.
const TOOL_MOUNT_TWIST: f64 = 7.0 * FRAC_PI_8;
/// The 24.4 mm bracket, the 7 mm Robotiq coupling and 100 mm on to the palm.
const PALM_IN_TOOL_MOUNT_Z: f64 = 0.1314;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PalmPose {
    pub position: [f64; 3],
    /// `w, x, y, z`, signed as `MuJoCo`'s `mju_mat2Quat` signs the simulator's `ee_quat`.
    pub orientation: [f64; 4],
}

/// The palm's pose in `base_link`, which is the DH base (`base`) turned 180° about z.
///
/// It is Reality Check's `gripperframe`, `tool0(q) · Rz(7π/8) · T(0, 0, 0.1314) · Rz(−π/2)`,
/// approaching along +z with the fingers opening along +y.
#[must_use]
pub fn palm_pose(joints: &Joints) -> PalmPose {
    PalmPose::new(&(tool0_pose(joints) * tool0_to_palm()))
}

/// The same as [`palm_pose`], so that recordings follow the API's convention.
#[must_use]
pub fn recorder_palm_pose(joints: &Joints) -> PalmPose {
    palm_pose(joints)
}

fn tool0_to_palm() -> Isometry3<f64> {
    Isometry3::rotation(Vector3::z() * TOOL_MOUNT_TWIST)
        * Isometry3::translation(0.0, 0.0, PALM_IN_TOOL_MOUNT_Z)
        * Isometry3::rotation(Vector3::z() * -FRAC_PI_2)
}

impl PalmPose {
    fn new(palm: &Isometry3<f64>) -> Self {
        let position = palm.translation.vector;
        let rotation = palm.rotation;
        let orientation = [rotation.w, rotation.i, rotation.j, rotation.k];
        // `mju_mat2Quat` makes w positive while the trace is, and otherwise the component of the
        // largest diagonal element; its strict comparisons give a tie to the later one.
        let diagonal = rotation.to_rotation_matrix().into_inner().diagonal();
        let positive = if diagonal.sum() > 0.0 {
            0
        } else if diagonal.x > diagonal.y && diagonal.x > diagonal.z {
            1
        } else if diagonal.y > diagonal.z {
            2
        } else {
            3
        };
        Self {
            position: [position.x, position.y, position.z],
            orientation: if orientation[positive] < 0.0 {
                orientation.map(|c| -c)
            } else {
                orientation
            },
        }
    }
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
    use nalgebra::{Unit, Vector4};
    use roxmltree::{Document, Node};
    use std::{process::Command, sync::LazyLock};
    use test_case::test_case;

    static ARM_URDF: LazyLock<Document<'static>> = LazyLock::new(|| {
        Document::parse(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../robot/urdf/ur12e.urdf"
        )))
        .unwrap()
    });

    /// Reality Check's `HOME_Q`.
    const START_POSE: Joints = [
        -2.932_028,
        -1.278_959,
        -2.076_159,
        -1.365_526,
        1.570_474,
        0.615_173_307,
    ];

    /// Reality Check's `gripperframe` in `base_link`, from `rc_engine.embodiment.robot_spec()` on
    /// `MuJoCo` 4.0.1, and its `mju_mat2Quat`. In the second the largest component is negative.
    #[test_case(START_POSE, [0.525_392_450, -0.066_382_726, 0.397_447_078], [-0.003_997_024, 0.006_454_021, 0.999_970_641, -0.001_042_118]; "start pose")]
    #[test_case([-1.54, -0.345, 0.029, 0.336, 3.113, 1.839], [-0.039_037_554, -1.126_273_645, 0.445_564_254], [0.520_668_067, -0.446_652_774, -0.548_440_670, 0.478_141_084]; "positive trace")]
    #[test_case([-0.451, 0.149, 2.342, -0.979, 0.567, 1.154], [0.202_435_442, 0.327_845_891, -0.396_406_236], [-0.479_088_392, 0.728_234_582, -0.487_608_752, -0.048_850_911]; "largest diagonal x")]
    fn simulator_palm_fixture(joints: Joints, xyz: [f64; 3], wxyz: [f64; 4]) {
        let pose = palm_pose(&joints);
        assert_abs_diff_eq!(
            Vector3::from(pose.position),
            Vector3::from(xyz),
            epsilon = 1e-6
        );
        assert_abs_diff_eq!(
            Vector4::from(pose.orientation),
            Vector4::from(wxyz),
            epsilon = 1e-6
        );
    }

    #[test_case(START_POSE)]
    #[test_case([0.0; 6])]
    #[test_case([1.0, -1.2, 2.0, -0.5, -1.0, 2.5])]
    fn recorder_palm_is_palm(joints: Joints) {
        assert_eq!(recorder_palm_pose(&joints), palm_pose(&joints));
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

    /// The palm has the 2F-140's own axes: the approach on z and the fingers' axis on y.
    #[test]
    fn palm_axes_match_gripper() {
        assert_abs_diff_eq!(
            tool0_to_palm().rotation.to_rotation_matrix(),
            gripper_pose("robotiq_140_base_link")
                .rotation
                .to_rotation_matrix(),
            epsilon = 1e-6
        );
    }
}
