import numpy as np
import pandas as pd
import pykitti
import math


def yaw_to_heading(yaw: float) -> float:
    return (math.pi / 2 - yaw) % (math.pi * 2)


def main():
    root, date, drive = 'data/kitti', '2011_09_30', '0033'
    dataset = pykitti.raw(root, date, drive)
    timestamps = np.array([t.timestamp() for t in dataset.timestamps])
    timestamps -= timestamps[0]
    size = len(dataset.oxts)
    accel = np.zeros((size, 3))
    gyro = np.zeros((size, 3))
    gnss = np.zeros((size, 3))
    euler = np.zeros((size, 3))
    velocity = np.zeros((size, 3))
    for i, oxts in enumerate(dataset.oxts):
        packet = oxts.packet
        gnss[i] = packet.lon, packet.lat, packet.alt
        accel[i] = packet.ax, -packet.ay, -packet.az
        gyro[i] = packet.wx, -packet.wy, -packet.wz
        euler[i] = packet.roll, packet.pitch, yaw_to_heading(packet.yaw)
        velocity[i] = packet.vn, packet.ve, -packet.vu
    euler = np.rad2deg(euler)

    index = pd.Index(timestamps, name="time")
    folder = 'data/pyins'
    columns = [
        'gyro_x', 'gyro_y', 'gyro_z', 'accel_x', 'accel_y', 'accel_z'
    ]
    data = np.hstack((gyro, accel))
    df = pd.DataFrame(data, columns=columns, index=index)
    df.to_csv(f'{folder}/imu.csv')

    columns = ['lon', 'lat', 'alt', 'VN', 'VE', 'VD']
    data = np.hstack((gnss, velocity))
    df = pd.DataFrame(data, columns=columns, index=index)
    df.to_csv(f'{folder}/gnss.csv')

    data = np.hstack((gnss, velocity, euler))
    columns = columns + ['roll', 'pitch', 'heading']
    df = pd.DataFrame(data, columns=columns, index=index)
    df.to_csv(f'{folder}/reference_trajectory.csv')


if __name__ == '__main__':
    main()
