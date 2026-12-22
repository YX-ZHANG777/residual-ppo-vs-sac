import numpy as np

GAIN = 10.0  # turns a position error (metres) into an action in [-1, 1]


def expert_action(obs: dict) -> np.ndarray:
    o = obs["observation"]
    grip, obj = o[0:3], o[3:6]
    finger_width = o[9] + o[10]
    goal = obs["desired_goal"]

    above_obj = obj + np.array([0.0, 0.0, 0.05])
    xy_err = np.linalg.norm(obj[:2] - grip[:2])
    z_err = grip[2] - obj[2]
    grasped = xy_err < 0.02 and abs(z_err) < 0.02 and finger_width < 0.06

    if grasped:  
        return _act(goal - grip, gripper=-1.0)
    if xy_err > 0.01:  
        return _act(above_obj - grip, gripper=1.0)
    if z_err > 0.01:  
        return _act(obj - grip, gripper=1.0)
    return _act(np.zeros(3), gripper=-1.0)  


def _act(delta: np.ndarray, gripper: float) -> np.ndarray:
    move = np.clip(delta * GAIN, -1.0, 1.0)
    return np.append(move, gripper).astype(np.float32)
