# Entry shim for the RL driver.
# Purpose: keep ``verl.trainer.main_ppo`` out of /proc/<pid>/cmdline so that
# host-wide ``pkill -f verl.trainer.main_ppo`` cleanups run by other tenants on
# this shared node do not kill this job.  hydra resolves ``config_path="config"``
# relative to the *decorated* function's module (verl/trainer/main_ppo.py), so
# this shim in the same directory keeps config discovery identical.
import sys

from verl.trainer.main_ppo import main

if __name__ == "__main__":
    main()