"""Physical constants.

All values follow Vallado, *Fundamentals of Astrodynamics and Applications*,
4th ed. (2013). One module, one set of constants -- never redefine these
inside a function.
"""

# Earth gravitational parameter [km^3/s^2]  (Vallado Ch. 2/11 examples)
MU_EARTH = 398600.4418

# Earth equatorial radius, WGS-84 [km]  (Vallado Ex. 8-4, Ex. 11-2)
R_EARTH = 6378.137

# Second zonal harmonic [-]  (Vallado Sec. 8.6.1)
J2 = 0.0010826269

# Earth rotation rate [rad/s]  (Vallado Sec. 3.2)
OMEGA_EARTH = 7.292115146706979e-5

# Earth eccentricity squared, WGS-84 [-]  (Vallado Sec. 3.2)
ECC_EARTH_SQ = 0.006694385

# Required nodal rate for a Sun-synchronous orbit [rad/s]
# 360 deg / 365.2421897 days  (Vallado Sec. 11.4.1)
OMEGA_DOT_SUNSYNC = 1.991063853e-7

# Time
SEC_PER_DAY = 86400.0
JD_J2000 = 2451545.0
