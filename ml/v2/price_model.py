"""Group v2 fitted model: predicted winning unit price, its spread, and the chance a bid wins.

The fitted numbers are written into this file as plain numbers (from fit_v2.py, which the app never runs).
Standard library only: no numpy, no pandas. Fitted on real DIBBS awards (see v2_model.json).

    1. last_price_adj = last award unit price x PPI(this month) / PPI(month of the last award)
    2. log(winning unit price) = INTERCEPT
                                 + b1 * log(last_price_adj)
                                 + b2 * log(quantity)
                                 + b3 * approved_source_only (1 or 0)
                                 + b4 * n_approved_sources
    3. The actual log price is spread around that prediction with standard deviation SIGMA, so
       P(win at bid b) = P(winning price > b) = 1 - Phi((ln b - predicted log price) / SIGMA).

PPI = BLS Producer Price Index (inflation by product group), monthly from Jan 2015 to Aug 2026. Months after
Aug 2026 use the Aug 2026 value; months before Jan 2015 use the Jan 2015 value.
"""
import math

INTERCEPT = 0.30061824422006517
COEFFICIENTS = {
    "log_last_price_adj": 0.9569967908774636,
    "log_quantity": -0.039541060229865366,
    "approved_source_only": 0.05043508288685654,
    "n_approved_sources": -0.0030934219055971128,
}
SIGMA = 0.5170105462838851  # standard deviation of log-price errors on the validation months
Z80 = 1.2816                # the 80% range is the prediction x exp(-/+ Z80 * SIGMA)

# Supply class (first 4 digits of the NSN) -> PPI series; every other class uses DEFAULT_SERIES.
FSC_SERIES = {
    "5305": "WPU1081", "5306": "WPU1081", "5310": "WPU1081",  # bolts, nuts, screws, washers
    "5340": "WPU10", "4730": "WPU10",                          # hardware, fittings: metals
    "5330": "WPU0713",                                         # rubber packing, gaskets, o-rings
    "6145": "WPU1026",                                         # wire and cable
}
DEFAULT_SERIES = "WPU10"  # metals and metal products (also used for the weapon classes)
PPI_START_YEAR = 2015     # each list below starts in January 2015, one value per month
PPI = {
    "WPU0713": [
        195.6, 195.7, 196, 195.9, 195.6, 195.5, 195.3, 195.3, 195.9, 195.9, 195.9, 195.8, 195, 195, 194.8,
        194.8, 194.9, 194.9, 194.9, 194.5, 194.6, 194.6, 194.5, 194.6, 195.9, 196, 196.6, 197.7, 198, 197.9,
        197.9, 197.9, 198, 198.2, 198.3, 198.1, 198.7, 199, 200, 200.6, 200.6, 200.9, 201.1, 201.4, 201.7,
        202.4, 202.4, 202.5, 203.8, 203.6, 203.7, 203.5, 204.3, 204.4, 204.6, 205, 205.2, 204.6, 204.5,
        204.5, 204.9, 205.2, 205.2, 205.5, 205.3, 205.3, 205, 205, 204.8, 205.2, 205.3, 205.4, 206.4, 206.3,
        207.1, 209.3, 212, 213.2, 215.005, 217.116, 219.915, 222.249, 223.174, 227.138, 235.56, 238.793,
        239.881, 242.141, 243.214, 245.954, 247.448, 248.583, 249.032, 250.33, 250.673, 251.194, 252.684,
        254.109, 254.445, 254.456, 253.735, 253.208, 254.449, 254.192, 254.367, 253.868, 254.213, 254.433,
        255.252, 255.994, 255.779, 256.263, 256.713, 257.203, 256.433, 256.919, 256.517, 256.499, 256.728,
        257.145, 258.489, 258.691, 259.014, 259.232, 259.543, 259.886, 259.929, 261.056, 261.05, 260.836,
        262.184, 262.314, 263.601, 263.514, 264.186, 268, 268.188, 269.262, 272.146, 272.189,
    ],
    "WPU10": [
        211.3, 206.9, 205.4, 204.2, 204, 203.3, 200.6, 197.6, 196.4, 193.9, 190.7, 188.8, 188.1, 188.5,
        190.3, 192.8, 195.4, 195.4, 196.7, 197.8, 196.3, 194.9, 196.5, 199.5, 202.2, 204.4, 206.2, 206.6,
        207, 207.3, 207.8, 208.9, 211.2, 210.4, 210.3, 211.3, 214.6, 216.4, 219.3, 222.6, 225.5, 227.4,
        226.9, 225.5, 225.3, 225.9, 226.6, 227.2, 226.1, 225.9, 227.5, 226, 223.5, 220.5, 220.1, 219.1,
        217.9, 216.2, 215.5, 216.9, 219.8, 218.5, 219.2, 215.9, 214.3, 215.3, 216.3, 218.7, 221.4, 222.2,
        224.4, 232.8, 241.5, 246.6, 260, 273.4, 283.8, 294.5, 305.713, 312.994, 318.335, 324.537, 332.097,
        331.867, 334.372, 330.014, 336.023, 341.67, 345.243, 339.968, 328.864, 324.291, 316.229, 308.808,
        308.255, 307.063, 309.964, 311.822, 314.568, 316.947, 318.434, 315.603, 310.956, 309.086, 306.748,
        304.403, 304.046, 308.284, 312.26, 314.377, 307.579, 307.893, 311.85, 310.675, 308.59, 305.478,
        304.976, 307.841, 308.632, 305.621, 306.869, 311.891, 320.721, 325.212, 329.961, 328.469, 331.281,
        333.104, 332.765, 337.898, 342.87, 353.258, 362.69, 367.964, 372.58, 375.246, 380.755, 383.88,
        385.342, 388.69,
    ],
    "WPU1026": [
        244.3, 242.7, 241.5, 241.4, 246.4, 242.5, 238.4, 236.3, 234.8, 233.5, 230.6, 226.3, 223.8, 224.6,
        226.8, 225.2, 224.5, 219.8, 221.3, 222.5, 219.6, 225.7, 225, 230.9, 230.2, 233.4, 230.9, 230.6, 230,
        229.5, 232.8, 237.7, 240.5, 242.5, 242.9, 245.8, 242.1, 247.3, 246.1, 249.5, 250.9, 253.8, 254.5,
        253, 243.2, 246.7, 247.7, 247.9, 247.7, 249.2, 248.9, 253.2, 253, 246.3, 246.6, 245.4, 244.3, 244.5,
        244.6, 245, 246.6, 244.4, 241, 238.5, 238.6, 239.6, 244.1, 248.8, 252.4, 253.7, 259.4, 266.4, 270.4,
        274.1, 286.5, 299, 309.9, 320.1, 324.557, 330.125, 331.113, 341.698, 346.657, 341.122, 342.739,
        349.709, 361.759, 366.524, 365.298, 360.613, 350.429, 350.252, 348.797, 346.527, 360.618, 364.166,
        374.505, 364.019, 361.192, 361.045, 347.473, 347.028, 351.755, 353.499, 348.187, 346.542, 346.757,
        348.045, 347.652, 352.604, 353.417, 365.563, 387.849, 386.135, 377.518, 368.236, 368.466, 374.181,
        369.961, 365.946, 367.566, 373.907, 387.304, 403.41, 398.684, 401.629, 419.077, 402.667, 394.684,
        408.56, 410.038, 425.348, 439.706, 444.541, 444.899, 444.542, 460.068, 468.032, 470.499, 481.694,
    ],
    "WPU1081": [
        189.6, 190.6, 190.5, 189.9, 190, 189.9, 189.8, 189.8, 190.5, 190.5, 190.1, 190, 191.6, 191.6, 191.6,
        191.6, 191.4, 191.1, 191.2, 191, 191.4, 191.2, 191.1, 191.2, 191.4, 191.6, 191.6, 191.8, 191.8,
        191.8, 191.9, 191.8, 191.8, 191.9, 191.8, 191.7, 191.3, 192.1, 192.6, 193.1, 193.2, 193.9, 196.6,
        196.8, 199.5, 201.5, 200, 204.2, 207.7, 208.4, 208.6, 208.6, 209.2, 209.8, 209.7, 210.1, 210, 209.7,
        210.1, 210.4, 211.9, 212, 211.8, 213.6, 219.2, 219.4, 219.4, 219.1, 219.2, 219.2, 218.9, 219.3,
        220.2, 221.8, 221.8, 229.8, 228.9, 238.7, 240.074, 248.09, 249.388, 251.658, 251.829, 253.666,
        261.19, 264.705, 265.619, 272.544, 283.646, 284.415, 287.505, 295.245, 296.058, 294.403, 292.53,
        293.097, 296.108, 301.039, 301.858, 303.144, 305.781, 307.303, 307.771, 308.32, 317.38, 315.598,
        316.528, 316.628, 322.171, 327.781, 329.064, 332.304, 330.402, 330.579, 330.416, 330.932, 336.037,
        335.769, 337.477, 337.563, 338.528, 339.977, 340.572, 341.796, 342.697, 342.813, 343.059, 343.389,
        342.547, 343.541, 346.498, 347.211, 349.353, 339.832, 340.033, 330.567, 330.962, 328.585, 329.461,
        329.559,
    ],
}


def ppi(fsc, year, month):
    """PPI value for a supply class in a given month (clamped to the first and last month of the table)."""
    values = PPI[FSC_SERIES.get(str(fsc), DEFAULT_SERIES)]
    i = (year - PPI_START_YEAR) * 12 + (month - 1)
    return values[min(max(i, 0), len(values) - 1)]


def adjusted_last_price(last_price, fsc, last_award_date, award_date):
    """Last award price expressed in the award month's dollars. Dates are datetime.date."""
    return last_price * (ppi(fsc, award_date.year, award_date.month)
                         / ppi(fsc, last_award_date.year, last_award_date.month))


def predict_log_price(last_price_adj, quantity, approved_source_only, n_approved_sources):
    """Predicted log of the winning unit price. last_price_adj and quantity must be > 0."""
    return (INTERCEPT
            + COEFFICIENTS["log_last_price_adj"] * math.log(last_price_adj)
            + COEFFICIENTS["log_quantity"] * math.log(quantity)
            + COEFFICIENTS["approved_source_only"] * (1.0 if approved_source_only else 0.0)
            + COEFFICIENTS["n_approved_sources"] * float(n_approved_sources))


def price_range_80(predicted_log_price):
    """(low, high): the winning price falls in this range 80% of the time if the spread is right."""
    return math.exp(predicted_log_price - Z80 * SIGMA), math.exp(predicted_log_price + Z80 * SIGMA)


def win_probability(bid, predicted_log_price):
    """P(winning price > bid): the chance a unit-price bid of `bid` is the lowest."""
    z = (math.log(bid) - predicted_log_price) / SIGMA
    return 1 - 0.5 * (1 + math.erf(z / math.sqrt(2)))
