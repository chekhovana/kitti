import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pyins
import pyins

def main():
    folder = 'data/original'
    reference_trajectory = pd.read_csv(f"{folder}/reference_trajectory.csv",
                                       index_col='time')
    imu = pd.read_csv(f"{folder}/imu.csv", index_col='time')
    gnss = pd.read_csv(f"{folder}/gnss.csv", index_col='time')
    position_meas = pyins.measurements.Position(gnss, 1.0)
    velocity_meas = pyins.measurements.NedVelocity(gnss, 0.3)
    increments = pyins.strapdown.compute_increments_from_imu(imu, 'rate')
    position_sd = 5.0
    velocity_sd = 0.5
    level_sd = 0.2
    azimuth_sd = 1.0
    pva_error = pyins.sim.generate_pva_error(position_sd, velocity_sd, level_sd,
                                             azimuth_sd, 0)
    pva_initial = pyins.sim.perturb_pva(reference_trajectory.iloc[0], pva_error)
    gyro_model = pyins.inertial_sensor.EstimationModel(
        bias_sd=300.0 * pyins.transform.DH_TO_RS,
        noise=1.0 * pyins.transform.DRH_TO_RRS,
        bias_walk=30.0 * pyins.transform.DH_TO_RS / 60)

    accel_model = pyins.inertial_sensor.EstimationModel(
        bias_sd=0.05,
        noise=0.1 / 60,
        bias_walk=0.01 / 60)
    result = pyins.filters.run_feedback_filter(
        pva_initial, position_sd, velocity_sd, level_sd, azimuth_sd,
        increments, gyro_model, accel_model,
        measurements=[position_meas, velocity_meas])


if __name__ == '__main__':
    main()
