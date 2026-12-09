"""Opt-in landing probe: legacy controller and bank, v2 touch and pose checks."""
import jax.numpy as jp

from .c_contact_acceptance import STABILIZED_S, VERSION, landing_checks
from .c_landing_env import RF
from .c_transfer_env import CTransferEnv


class CCoreLandingEnv(CTransferEnv):
    core_acceptance = True
    metric_names = (*CTransferEnv.metric_names, "destination_loaded_latch")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.owner.release_pairs = RF, jp.array([self.src_id,self.target_id])
        self.owner.measure_tread_kinematics = True
        self.stable_count = round(STABILIZED_S/self.dt) + 1
        self.contracts["environment"].update(physical_acceptance=VERSION,registration="tread_center",
                                             destination_stabilization="post_ramp_all_epochs")
        self.contracts["observation"]["id"] = "c_reverse_toe_loading_obs_v2"

    def _landing_checks(self, receipt, was_loaded, allowed):
        epochs = (receipt.applied,receipt.endpoint,receipt.current)
        return landing_checks(jp,tuple(e.tread_kinematics for e in epochs),1,self.origin,self.rot,was_loaded,allowed)
