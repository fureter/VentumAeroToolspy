import numpy as np

class GNSSSatellite(object):
    MU = 3.986005E14
    OMEGA_E_DOT = 7.2921151467e-5
    GPS_WEEK = 604800.0
    def __init__(self, prn_id, health_bits, e, toa, inclination, rate_of_right_ascen, sqrt_a, right_acen_at_week,
                 arg_of_perig, mean_anom, af_0, af_1, week_of_applicability):
        self.prn_id = prn_id
        self.health_bits = health_bits
        self.e = e
        self.toa = toa
        self.i0 = inclination
        self.omega_dot = rate_of_right_ascen
        self.sqrt_a = sqrt_a
        self.a = self.sqrt_a**2
        self.n = np.sqrt(GNSSSatellite.MU / self.a**3)
        self.omega0 = right_acen_at_week
        self.omega = arg_of_perig
        self.m0 = mean_anom
        self.af_0 = af_0
        self.af_1 = af_1
        self.week_of_applicability = week_of_applicability

        self.time = None
        self.ecef = None

    def ecef_dynamcis(self, time):
        # if time in self.time:
        #         return self.ecef[abs(self.time[time] - time).argmin()]

        tk = time - self.toa
        tk[tk > GNSSSatellite.GPS_WEEK/2] -= GNSSSatellite.GPS_WEEK
        tk[tk < GNSSSatellite.GPS_WEEK/2] += GNSSSatellite.GPS_WEEK
        mk = self.m0 + self.n * tk
        ek = mk

        #TODO: handle root finding better
        for _ in range(10):
            ek = ek - (ek - self.e * np.sin(ek) - mk) / (1.0 - self.e * np.cos(ek))

        cek = np.cos(ek)
        sek = np.sin(ek)
        one_minus_ecos = 1.0 - self.e * cek

        svk = (np.sqrt(1.0 - self.e**2) * np.sin(ek)) / (1.0 - self.e * np.cos(ek))
        cvk = (np.cos(ek) - self.e) / (1.0 - self.e * np.cos(ek))
        vk = np.atan2(svk, cvk)
        uk = vk + self.omega

        rk = self.a * (1.0 - self.e * np.cos(ek))
        cuk = np.cos(uk)
        suk = np.sin(uk)
        xp = rk * cuk
        yp = rk * suk

        ek_dot = self.n / one_minus_ecos
        vk_dot = ek_dot * np.sqrt(1.0 - self.e ** 2) / one_minus_ecos
        uk_dot = vk_dot
        rk_dot = self.a * self.e * sek * ek_dot

        xp_dot = rk_dot * cuk - rk * suk * uk_dot
        yp_dot = rk_dot * suk + rk * cuk * uk_dot

        omega_k = self.omega0 + (self.omega_dot - GNSSSatellite.OMEGA_E_DOT) * tk - GNSSSatellite.OMEGA_E_DOT * self.toa
        omega_k_dot = self.omega_dot - GNSSSatellite.OMEGA_E_DOT

        co = np.cos(omega_k)
        so = np.sin(omega_k)
        ci = np.cos(self.i0)
        si = np.sin(self.i0)

        x = xp * np.cos(omega_k) - yp * np.cos(self.i0) * np.sin(omega_k)
        y = xp * np.sin(omega_k) + yp * np.cos(self.i0) * np.cos(omega_k)
        z = yp * np.sin(self.i0)
        vx = ((xp_dot - yp * ci * omega_k_dot) * co - (xp * omega_k_dot + yp_dot * ci) * so)
        vy = ((xp_dot - yp * ci * omega_k_dot) * so + (xp * omega_k_dot + yp_dot * ci) * co)
        vz = yp_dot * si

        return np.array([x, y, z, vx, vy, vz]).T

    def cache_ecef_dynamics(self, timespan):
        self.time = np.linspace(timespan[0], timespan[1],timespan[1] - timespan[0])
        self.ecef = self.ecef_dynamcis(self.time)

    @classmethod
    def satellite_from_yuma_param(cls, prn_id, health_bits, e, toa, inclination, rare_of_right_ascen, sqrt_a, right_acen_at_week,
                 arg_of_perig, mean_anom, af_0, af_1, week_of_applicability):
        return GNSSSatellite(prn_id, health_bits, e, toa, inclination, rare_of_right_ascen, sqrt_a, right_acen_at_week,
                 arg_of_perig, mean_anom, af_0, af_1, week_of_applicability)

class GNSSConstellation(object):
    def __init__(self, yuma_filepath):
        self.satellites = dict()
        self.yuma_filepath = yuma_filepath
        self.week_number = np.nan
        self.load_from_yuma()

    def load_from_yuma(self):
        prn_id = np.nan
        health = np.nan
        eccentricity = np.nan
        toa = np.nan
        inclination = np.nan
        rare_of_right_ascen = np.nan
        sqrt_a = np.nan
        right_acen_at_week = np.nan
        arg_of_perig = np.nan
        mean_anom = np.nan
        af_0 = np.nan
        af_1 = np.nan
        week_of_applicability = np.nan

        with open(self.yuma_filepath) as f:
            for line in f:
                if 'ID' in line:
                    if not np.isnan(prn_id):
                        self.satellites[prn_id] = GNSSSatellite.satellite_from_yuma_param(prn_id, health, eccentricity,
                                                                                          toa, inclination,
                                                                                          rare_of_right_ascen,
                                                                                          sqrt_a, right_acen_at_week,
                                                                                          arg_of_perig, mean_anom, af_0,
                                                                                          af_1,
                                                                                          week_of_applicability)
                    prn_id = float(line.split(':')[1])
                if 'Health' in line:
                    health = float(line.split(':')[1])
                if 'Eccentricity' in line:
                    eccentricity = float(line.split(':')[1])
                if 'Time of Applicability(s)' in line:
                    toa = float(line.split(':')[1])
                if 'Orbital Inclination(rad)' in line:
                    inclination = float(line.split(':')[1])
                if 'Rate of Right Ascen(r/s)' in line:
                    rare_of_right_ascen = float(line.split(':')[1])
                if 'SQRT(A)  (m 1/2)' in line:
                    sqrt_a = float(line.split(':')[1])
                if 'Right Ascen at Week(rad)' in line:
                    right_acen_at_week = float(line.split(':')[1])
                if 'Argument of Perigee(rad)' in line:
                    arg_of_perig = float(line.split(':')[1])
                if 'Mean Anom(rad)' in line:
                    mean_anom = float(line.split(':')[1])
                if 'Af0(s)' in line:
                    af_0 = float(line.split(':')[1])
                if 'Af1(s/s)' in line:
                    af_1 = float(line.split(':')[1])
                if 'week' in line:
                    week_of_applicability = float(line.split(':')[1])

            self.satellites[prn_id] = GNSSSatellite.satellite_from_yuma_param(prn_id, health, eccentricity,
                                                                              toa, inclination,
                                                                              rare_of_right_ascen,
                                                                              sqrt_a, right_acen_at_week,
                                                                              arg_of_perig, mean_anom, af_0,
                                                                              af_1,
                                                                              week_of_applicability)
