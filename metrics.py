"""Pure scoring logic. Real state observations are provided by the MuJoCo runner."""
import math

def summarize(*, lift_m, simultaneous_finger_contact_s, supported_lift_s,
              final_xy_error_m, final_height_error_m, final_cube_speed_m_s,
              arm_departed, model_invalid=False):
    """Never report success unless observed contact, carry, release, and placement pass."""
    checks = {
        'physics_stable': not model_invalid,
        'two_finger_contact': simultaneous_finger_contact_s >= 0.08,
        'cube_lifted_6cm': lift_m >= 0.06,
        'supported_carry': supported_lift_s >= 0.10,
        'within_goal_5cm': final_xy_error_m <= 0.05,
        'landed_on_table': abs(final_height_error_m) <= 0.035,
        'cube_at_rest': final_cube_speed_m_s <= 0.08,
        'gripper_retracted': arm_departed,
    }
    return {'success': int(all(checks.values())), **{f'check_{k}':int(v) for k,v in checks.items()}}
