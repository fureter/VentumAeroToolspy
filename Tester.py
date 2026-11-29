import os

import numpy as np
from matplotlib import pyplot as plt

from gnc.navigation.gnss.acq_engine import acq_iq_example
from simulation.environment.gnss_constellation import GNSSConstellation


def main():
    gnss_const = GNSSConstellation(os.path.join(os.path.dirname(__file__), 'data','gnss','almanac.yuma.week0397.589824.yuma'))
    gnss_const.load_from_yuma()
    gps_start = 350000
    timespan = np.array([0,3600*12]) + gps_start
    for sv in range(1,33):
        gnss_const.satellites[sv].cache_ecef_dynamics(timespan)
    fig = plt.figure(figsize=(10,10))
    ax = fig.add_subplot(projection='3d')
    for sv in range(1,33):
        ax.plot(gnss_const.satellites[sv].ecef[:,0], gnss_const.satellites[sv].ecef[:,1], gnss_const.satellites[sv].ecef[:,2],
                label='PRN%s' % sv)
    ax.set_title('GPS Constellation t=%s-%s' % (timespan[1], timespan[0]))
    ax.set_xlabel('ECEF-X [m]')
    ax.set_ylabel('ECEF-Y [m]')
    ax.set_zlabel('ECEF-Z [m]')
    ax.legend()
    plt.show()

if "__main__" in __name__:
    main()
