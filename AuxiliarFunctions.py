import numpy as np
from matplotlib import pyplot as plt

# def wrap_angle(angle):
#     """ Wraps angle between -pi and pi 

#     @type  angle: float or numpy array
#     @param angle: angle in radians

#     @rtype:   float or numpy array
#     @return:  angle in radians between -Pi to Pi
#     """
#     if isinstance(angle, float) or isinstance(angle, int):
#         return (angle + ( 2.0 * np.pi * np.floor( ( np.pi - angle ) / ( 2.0 * np.pi ) ) ) )
#     elif isinstance(angle, np.ndarray):
#         return (angle + np.pi) % (2 * np.pi ) - np.pi 
#     elif isinstance(angle, list):
#         ret = []
#         for i in angle:
#             ret.append(wrap_angle(i))
#         return ret
#     else:
#         raise NameError('wrap_angle')
    
def wrap_angle(a):
    return (a + np.pi) % (2*np.pi) - np.pi
