"""
Time factories: sidereal time for frame rotations and epoch handling.

Registered functions
--------------------
util.gmst -- seconds since J2000 -> Greenwich mean sidereal time [rad], wrapped to [0, 2 pi)
"""

import casadi as ca

from machina.library.registry import register
from machina.model.descriptor import FunctionDescriptor


@register('util.gmst')
def make_gmst() -> FunctionDescriptor:
    """
        Factory for J2000, seconds -> GMST angle (wrapped 0, 2pi)

        Factory Parameters
        -------------------
        none

        Function interface
        -------------------
        Inputs
            t_j2000 : (1, 1) -- time since J2000 [sec]

        Outputs:
            theta : (1, 1) -- GMST angle [rad], [0, 2pi)

        Notes:
            Uses the Vallado polynomial
    """

    t_j2000_s = ca.SX.sym('t_j2000')
    T_UT1 = t_j2000_s / (36525.0 * 86400.0)
    theta_g_sec = 67310.54841 + (876600 * 60* 60 + 8640184.812866) * T_UT1 + 0.093104*T_UT1**2 - 6.2e-6 * T_UT1**3
    theta_g_sec = ca.fmod(ca.fmod(theta_g_sec, 86400) + 86400, 86400) # handle negative values smoothly, may revist if this slows evals significantly
    theta_g_rad = theta_g_sec * (2*ca.pi / 86400)

    fn = ca.Function(
        'gmst',
        [t_j2000_s], [theta_g_rad],
        ['t_j2000'], ['theta_g']
    )

    return FunctionDescriptor(
        fn,
        description="Seconds since J2000 to the GMST angle [rad], wrapped to [0, 2 pi)"
    )




