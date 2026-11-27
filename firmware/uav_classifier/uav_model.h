
#pragma once
#include <stdint.h>
#include <string.h>

#define UAV_N_FEATURES 13
#define UAV_N_CLASSES 3

// Input order: x[i] must hold this feature
static const char *UAV_FEATURE_NAMES[UAV_N_FEATURES] = {
    "packet_rate_hz", "packet_size_bytes", "latency_ms", "packet_loss_pct", "vehicle_speed_mps", "altitude_m", "altitude_change_mps", "mode_switches_last_5s", "auth_failure_flag", "anomaly_score", "packet_type", "flight_mode", "gps_status"
};

static const char *UAV_CLASS_NAMES[UAV_N_CLASSES] = {
    "NORMAL", "CONSTRAINED", "SUSPICIOUS"
};

// Text categories -> numbers (index in these lists)
#define UAV_N_PACKET_TYPE 4
static const char *UAV_PACKET_TYPE[UAV_N_PACKET_TYPE] = {
    "ATTITUDE", "GLOBAL_POSITION_INT", "HIGHRES_IMU", "NONE"
};
#define UAV_N_FLIGHT_MODE 10
static const char *UAV_FLIGHT_MODE[UAV_N_FLIGHT_MODE] = {
    "ALTCTL", "LAND", "LOITER", "MANUAL", "MISSION", "OFFBOARD", "POSCTL", "RTL", "TAKEOFF", "UNKNOWN"
};
#define UAV_N_GPS_STATUS 5
static const char *UAV_GPS_STATUS[UAV_N_GPS_STATUS] = {
    "2D_FIX", "3D_FIX", "NO_FIX", "NO_GPS", "UNKNOWN"
};

// Returns the code of `text` in `table`, or `fallback` if not found.
static float uav_encode(const char *text, const char **table, int n, int fallback) {
    for (int i = 0; i < n; i++) if (strcmp(text, table[i]) == 0) return (float)i;
    return (float)fallback;
}

static void uav_tree_0(const float *x, double *score) {
    if ((double)x[4] <= 9.875) {
        if ((double)x[0] <= 240.90000152587891) {
            if ((double)x[3] <= 5.8199999332427979) {
                if ((double)x[6] <= -0.23499999195337296) {
                    score[0] += 0.36363636363636365; score[2] += 0.63636363636363635;
                } else {
                    if ((double)x[5] <= 27.414999961853027) {
                        if ((double)x[1] <= 59.649999618530273) {
                            score[0] += 1.0;
                        } else {
                            score[0] += 0.95454545454545459; score[1] += 0.045454545454545456;
                        }
                    } else {
                        score[0] += 0.5714285714285714; score[2] += 0.42857142857142855;
                    }
                }
            } else {
                if ((double)x[6] <= -0.42999999225139618) {
                    if ((double)x[5] <= 2.2649999856948853) {
                        score[1] += 0.5; score[2] += 0.5;
                    } else {
                        score[1] += 1.0;
                    }
                } else {
                    if ((double)x[4] <= 4.8499999046325684) {
                        if ((double)x[2] <= 51.399999618530273) {
                            score[1] += 0.875; score[2] += 0.125;
                        } else {
                            score[1] += 1.0;
                        }
                    } else {
                        if ((double)x[0] <= 234.79000091552734) {
                            score[1] += 1.0;
                        } else {
                            score[1] += 0.625; score[2] += 0.375;
                        }
                    }
                }
            }
        } else {
            if ((double)x[7] <= 1.5) {
                if ((double)x[1] <= 58.149999618530273) {
                    if ((double)x[6] <= 0.80000001192092896) {
                        if ((double)x[5] <= -0.004999999888241291) {
                            score[0] += 0.1111111111111111; score[1] += 0.44444444444444442; score[2] += 0.44444444444444442;
                        } else {
                            score[0] += 0.0057142857142857143; score[1] += 0.011428571428571429; score[2] += 0.98285714285714287;
                        }
                    } else {
                        score[1] += 0.46153846153846156; score[2] += 0.53846153846153844;
                    }
                } else {
                    if ((double)x[1] <= 60.950000762939453) {
                        if ((double)x[5] <= -0.27500000596046448) {
                            score[1] += 1.0;
                        } else {
                            score[0] += 0.86306653809064615; score[1] += 0.11378977820636453; score[2] += 0.023143683702989398;
                        }
                    } else {
                        score[0] += 0.21428571428571427; score[1] += 0.7857142857142857;
                    }
                }
            } else {
                score[2] += 1.0;
            }
        }
    } else {
        score[2] += 1.0;
    }
}

static void uav_tree_1(const float *x, double *score) {
    if ((double)x[3] <= 5.6949999332427979) {
        if ((double)x[3] <= 4.1449999809265137) {
            if ((double)x[3] <= 4.0099999904632568) {
                if ((double)x[4] <= 0.064999999478459358) {
                    if ((double)x[4] <= 0.044999999925494194) {
                        score[2] += 1.0;
                    } else {
                        score[0] += 0.125; score[2] += 0.875;
                    }
                } else {
                    score[2] += 1.0;
                }
            } else {
                if ((double)x[2] <= 1.6500000357627869) {
                    score[0] += 0.55555555555555558; score[2] += 0.44444444444444442;
                } else {
                    if ((double)x[1] <= 59.75) {
                        score[2] += 1.0;
                    } else {
                        score[0] += 1.0;
                    }
                }
            }
        } else {
            if ((double)x[3] <= 4.3949999809265137) {
                if ((double)x[0] <= 279.7449951171875) {
                    if ((double)x[7] <= 2.0) {
                        score[0] += 1.0;
                    } else {
                        score[2] += 1.0;
                    }
                } else {
                    if ((double)x[4] <= 0.034999999217689037) {
                        if ((double)x[1] <= 59.049999237060547) {
                            score[2] += 1.0;
                        } else {
                            score[0] += 0.8666666666666667; score[2] += 0.13333333333333333;
                        }
                    } else {
                        if ((double)x[7] <= 2.0) {
                            score[0] += 0.83333333333333337; score[2] += 0.16666666666666666;
                        } else {
                            score[2] += 1.0;
                        }
                    }
                }
            } else {
                if ((double)x[0] <= 325.40499877929688) {
                    if ((double)x[7] <= 1.5) {
                        if ((double)x[0] <= 284.98001098632812) {
                            score[0] += 0.97708674304418985; score[1] += 0.011456628477905073; score[2] += 0.011456628477905073;
                        } else {
                            score[0] += 1.0;
                        }
                    } else {
                        score[2] += 1.0;
                    }
                } else {
                    score[0] += 0.54545454545454541; score[2] += 0.45454545454545453;
                }
            }
        }
    } else {
        if ((double)x[2] <= 29.000000953674316) {
            if ((double)x[0] <= 239.14499664306641) {
                score[0] += 0.18181818181818182; score[2] += 0.81818181818181823;
            } else {
                if ((double)x[5] <= 0.07500000111758709) {
                    if ((double)x[5] <= 0.014999999664723873) {
                        score[2] += 1.0;
                    } else {
                        score[0] += 0.5; score[2] += 0.5;
                    }
                } else {
                    score[2] += 1.0;
                }
            }
        } else {
            score[1] += 1.0;
        }
    }
}

static void uav_tree_2(const float *x, double *score) {
    if ((double)x[7] <= 1.5) {
        if ((double)x[6] <= -0.45499999821186066) {
            if ((double)x[4] <= 5.2549998760223389) {
                if ((double)x[1] <= 57.600000381469727) {
                    score[1] += 0.8571428571428571; score[2] += 0.14285714285714285;
                } else {
                    if ((double)x[2] <= 4.5499999523162842) {
                        score[0] += 1.0;
                    } else {
                        score[0] += 0.7142857142857143; score[1] += 0.2857142857142857;
                    }
                }
            } else {
                if ((double)x[6] <= -1.2100000083446503) {
                    score[2] += 1.0;
                } else {
                    score[1] += 1.0;
                }
            }
        } else {
            if ((double)x[2] <= 29.850000858306885) {
                if ((double)x[6] <= -0.004999999888241291) {
                    if ((double)x[6] <= -0.20499999821186066) {
                        score[0] += 0.61538461538461542; score[2] += 0.38461538461538464;
                    } else {
                        if ((double)x[11] <= 4.5) {
                            score[0] += 0.92443324937027704; score[2] += 0.075566750629722929;
                        } else {
                            score[0] += 1.0;
                        }
                    }
                } else {
                    if ((double)x[4] <= 0.24499999731779099) {
                        if ((double)x[11] <= 4.5) {
                            score[0] += 0.87250996015936255; score[2] += 0.12749003984063745;
                        } else {
                            score[0] += 1.0;
                        }
                    } else {
                        if ((double)x[11] <= 4.5) {
                            score[0] += 0.25773195876288657; score[2] += 0.74226804123711343;
                        } else {
                            score[0] += 1.0;
                        }
                    }
                }
            } else {
                score[1] += 1.0;
            }
        }
    } else {
        score[2] += 1.0;
    }
}

static void uav_tree_3(const float *x, double *score) {
    if ((double)x[7] <= 1.5) {
        if ((double)x[6] <= -1.004999965429306) {
            if ((double)x[6] <= -1.9300000667572021) {
                score[2] += 1.0;
            } else {
                if ((double)x[4] <= 0.58500000834465027) {
                    score[0] += 1.0;
                } else {
                    score[0] += 0.66666666666666663; score[2] += 0.33333333333333331;
                }
            }
        } else {
            if ((double)x[0] <= 255.46000671386719) {
                if ((double)x[1] <= 57.950000762939453) {
                    if ((double)x[5] <= 18.235000610351562) {
                        if ((double)x[3] <= 22.449999809265137) {
                            score[0] += 0.025000000000000001; score[1] += 0.84999999999999998; score[2] += 0.125;
                        } else {
                            score[1] += 1.0;
                        }
                    } else {
                        if ((double)x[5] <= 27.494999885559082) {
                            score[0] += 0.07407407407407407; score[1] += 0.55555555555555558; score[2] += 0.37037037037037035;
                        } else {
                            score[1] += 1.0;
                        }
                    }
                } else {
                    if ((double)x[2] <= 29.499999523162842) {
                        if ((double)x[6] <= -0.23499999940395355) {
                            score[0] += 0.61538461538461542; score[2] += 0.38461538461538464;
                        } else {
                            score[0] += 0.97826086956521741; score[2] += 0.021739130434782608;
                        }
                    } else {
                        score[1] += 1.0;
                    }
                }
            } else {
                if ((double)x[1] <= 58.350000381469727) {
                    if ((double)x[4] <= 0.014999999664723873) {
                        if ((double)x[6] <= -0.0099999997764825821) {
                            score[0] += 0.5; score[1] += 0.375; score[2] += 0.125;
                        } else {
                            score[2] += 1.0;
                        }
                    } else {
                        if ((double)x[4] <= 1.2750000357627869) {
                            score[1] += 0.0625; score[2] += 0.9375;
                        } else {
                            score[0] += 0.018691588785046728; score[2] += 0.98130841121495327;
                        }
                    }
                } else {
                    if ((double)x[5] <= -0.26999999582767487) {
                        if ((double)x[2] <= 137.14999389648438) {
                            score[0] += 0.22222222222222221; score[1] += 0.77777777777777779;
                        } else {
                            score[1] += 1.0;
                        }
                    } else {
                        if ((double)x[1] <= 58.75) {
                            score[0] += 0.70652173913043481; score[1] += 0.19565217391304349; score[2] += 0.097826086956521743;
                        } else {
                            score[0] += 0.92391304347826086; score[1] += 0.065217391304347824; score[2] += 0.010869565217391304;
                        }
                    }
                }
            }
        }
    } else {
        score[2] += 1.0;
    }
}

static void uav_tree_4(const float *x, double *score) {
    if ((double)x[7] <= 1.5) {
        if ((double)x[2] <= 29.850000858306885) {
            if ((double)x[5] <= 18.700000762939453) {
                if ((double)x[5] <= 16.154999732971191) {
                    if ((double)x[3] <= 8.0400002002716064) {
                        if ((double)x[3] <= 3.4950000047683716) {
                            score[2] += 1.0;
                        } else {
                            score[0] += 0.99732620320855614; score[2] += 0.0026737967914438501;
                        }
                    } else {
                        score[2] += 1.0;
                    }
                } else {
                    if ((double)x[4] <= 1.7399999499320984) {
                        if ((double)x[2] <= 1.550000011920929) {
                            score[0] += 0.76923076923076927; score[2] += 0.23076923076923078;
                        } else {
                            score[0] += 0.96842105263157896; score[2] += 0.031578947368421054;
                        }
                    } else {
                        if ((double)x[4] <= 3.5) {
                            score[0] += 0.10714285714285714; score[2] += 0.8928571428571429;
                        } else {
                            score[0] += 0.65000000000000002; score[2] += 0.34999999999999998;
                        }
                    }
                }
            } else {
                if ((double)x[6] <= -0.004999999888241291) {
                    if ((double)x[3] <= 3.6450001001358032) {
                        score[2] += 1.0;
                    } else {
                        if ((double)x[0] <= 316.39500427246094) {
                            score[0] += 0.92708333333333337; score[2] += 0.072916666666666671;
                        } else {
                            score[0] += 0.16666666666666666; score[2] += 0.83333333333333337;
                        }
                    }
                } else {
                    if ((double)x[0] <= 297.7550048828125) {
                        if ((double)x[5] <= 28.340000152587891) {
                            score[0] += 0.28125; score[2] += 0.71875;
                        } else {
                            score[0] += 1.0;
                        }
                    } else {
                        score[2] += 1.0;
                    }
                }
            }
        } else {
            score[1] += 1.0;
        }
    } else {
        score[2] += 1.0;
    }
}

static void uav_tree_5(const float *x, double *score) {
    if ((double)x[2] <= 31.049999713897705) {
        if ((double)x[1] <= 58.549999237060547) {
            if ((double)x[5] <= 18.409999847412109) {
                if ((double)x[1] <= 58.149999618530273) {
                    if ((double)x[1] <= 57.75) {
                        score[2] += 1.0;
                    } else {
                        if ((double)x[0] <= 240.22500610351562) {
                            score[0] += 0.66666666666666663; score[2] += 0.33333333333333331;
                        } else {
                            score[0] += 0.044117647058823532; score[2] += 0.95588235294117652;
                        }
                    }
                } else {
                    if ((double)x[7] <= 2.0) {
                        if ((double)x[5] <= 17.010000228881836) {
                            score[0] += 0.9285714285714286; score[2] += 0.071428571428571425;
                        } else {
                            score[0] += 0.5714285714285714; score[2] += 0.42857142857142855;
                        }
                    } else {
                        score[2] += 1.0;
                    }
                }
            } else {
                if ((double)x[11] <= 6.5) {
                    if ((double)x[6] <= 0.36999998986721039) {
                        score[2] += 1.0;
                    } else {
                        if ((double)x[2] <= 2.3500000238418579) {
                            score[2] += 1.0;
                        } else {
                            score[0] += 0.14285714285714285; score[2] += 0.8571428571428571;
                        }
                    }
                } else {
                    score[0] += 0.1111111111111111; score[2] += 0.88888888888888884;
                }
            }
        } else {
            if ((double)x[3] <= 4.0099999904632568) {
                if ((double)x[0] <= 242.20999908447266) {
                    score[0] += 0.22222222222222221; score[2] += 0.77777777777777779;
                } else {
                    score[2] += 1.0;
                }
            } else {
                if ((double)x[7] <= 1.5) {
                    if ((double)x[6] <= 1.4750000238418579) {
                        if ((double)x[6] <= -1.625) {
                            score[0] += 0.8571428571428571; score[2] += 0.14285714285714285;
                        } else {
                            score[0] += 0.99213372664700095; score[2] += 0.0078662733529990172;
                        }
                    } else {
                        score[0] += 0.44444444444444442; score[2] += 0.55555555555555558;
                    }
                } else {
                    score[2] += 1.0;
                }
            }
        }
    } else {
        score[1] += 1.0;
    }
}

static void uav_tree_6(const float *x, double *score) {
    if ((double)x[7] <= 1.5) {
        if ((double)x[3] <= 5.8900001049041748) {
            if ((double)x[3] <= 4.0) {
                score[2] += 1.0;
            } else {
                if ((double)x[1] <= 60.850000381469727) {
                    if ((double)x[0] <= 168.38500213623047) {
                        score[0] += 0.875; score[1] += 0.125;
                    } else {
                        if ((double)x[6] <= 1.4049999713897705) {
                            score[0] += 0.99256505576208176; score[1] += 0.004646840148698885; score[2] += 0.0027881040892193307;
                        } else {
                            score[0] += 0.80000000000000004; score[2] += 0.20000000000000001;
                        }
                    }
                } else {
                    score[0] += 0.84615384615384615; score[1] += 0.15384615384615385;
                }
            }
        } else {
            if ((double)x[1] <= 55.549999237060547) {
                if ((double)x[4] <= 9.2199997901916504) {
                    if ((double)x[3] <= 29.409999847412109) {
                        if ((double)x[4] <= 0.014999999664723873) {
                            score[1] += 0.20000000000000001; score[2] += 0.80000000000000004;
                        } else {
                            score[1] += 0.055555555555555552; score[2] += 0.94444444444444442;
                        }
                    } else {
                        score[1] += 1.0;
                    }
                } else {
                    score[2] += 1.0;
                }
            } else {
                if ((double)x[3] <= 14.889999866485596) {
                    if ((double)x[3] <= 11.575000286102295) {
                        if ((double)x[5] <= 17.304999351501465) {
                            score[0] += 0.0076335877862595417; score[1] += 0.99236641221374045;
                        } else {
                            score[1] += 0.71875; score[2] += 0.28125;
                        }
                    } else {
                        if ((double)x[3] <= 13.649999618530273) {
                            score[1] += 0.15384615384615385; score[2] += 0.84615384615384615;
                        } else {
                            score[1] += 0.84210526315789469; score[2] += 0.15789473684210525;
                        }
                    }
                } else {
                    if ((double)x[6] <= 2.7699999809265137) {
                        if ((double)x[4] <= 9.6100001335144043) {
                            score[1] += 0.9732142857142857; score[2] += 0.026785714285714284;
                        } else {
                            score[1] += 0.42857142857142855; score[2] += 0.5714285714285714;
                        }
                    } else {
                        score[1] += 0.59999999999999998; score[2] += 0.40000000000000002;
                    }
                }
            }
        }
    } else {
        score[2] += 1.0;
    }
}

static void uav_tree_7(const float *x, double *score) {
    if ((double)x[1] <= 58.75) {
        if ((double)x[7] <= 1.5) {
            if ((double)x[2] <= 30.949999809265137) {
                if ((double)x[0] <= 294.20999145507812) {
                    if ((double)x[5] <= 19.184999465942383) {
                        if ((double)x[4] <= 0.35000000149011612) {
                            score[0] += 0.90243902439024393; score[2] += 0.097560975609756101;
                        } else {
                            score[0] += 0.25641025641025639; score[2] += 0.74358974358974361;
                        }
                    } else {
                        if ((double)x[5] <= 22.635000228881836) {
                            score[2] += 1.0;
                        } else {
                            score[0] += 0.083333333333333329; score[2] += 0.91666666666666663;
                        }
                    }
                } else {
                    if ((double)x[3] <= 4.0600000619888306) {
                        score[2] += 1.0;
                    } else {
                        if ((double)x[1] <= 58.19999885559082) {
                            score[2] += 1.0;
                        } else {
                            score[0] += 0.8571428571428571; score[2] += 0.14285714285714285;
                        }
                    }
                }
            } else {
                score[1] += 1.0;
            }
        } else {
            score[2] += 1.0;
        }
    } else {
        if ((double)x[2] <= 28.700000762939453) {
            if ((double)x[4] <= 0.064999999478459358) {
                if ((double)x[1] <= 59.149999618530273) {
                    if ((double)x[0] <= 274.53500366210938) {
                        if ((double)x[3] <= 4.5199999809265137) {
                            score[0] += 0.16666666666666666; score[2] += 0.83333333333333337;
                        } else {
                            score[0] += 0.953125; score[2] += 0.046875;
                        }
                    } else {
                        if ((double)x[11] <= 1.5) {
                            score[2] += 1.0;
                        } else {
                            score[0] += 0.71241830065359479; score[2] += 0.28758169934640521;
                        }
                    }
                } else {
                    if ((double)x[5] <= -0.095000002533197403) {
                        if ((double)x[5] <= -0.2199999988079071) {
                            score[0] += 0.93333333333333335; score[2] += 0.066666666666666666;
                        } else {
                            score[0] += 0.20833333333333334; score[2] += 0.79166666666666663;
                        }
                    } else {
                        if ((double)x[1] <= 59.25) {
                            score[0] += 0.83076923076923082; score[2] += 0.16923076923076924;
                        } else {
                            score[0] += 0.94315789473684208; score[2] += 0.056842105263157895;
                        }
                    }
                }
            } else {
                if ((double)x[1] <= 59.25) {
                    if ((double)x[5] <= 6.625) {
                        score[2] += 1.0;
                    } else {
                        if ((double)x[5] <= 17.654999732971191) {
                            score[0] += 0.91304347826086951; score[2] += 0.086956521739130432;
                        } else {
                            score[0] += 0.31343283582089554; score[2] += 0.68656716417910446;
                        }
                    }
                } else {
                    if ((double)x[6] <= -0.42499999701976776) {
                        if ((double)x[1] <= 59.75) {
                            score[0] += 0.18181818181818182; score[2] += 0.81818181818181823;
                        } else {
                            score[0] += 0.42857142857142855; score[2] += 0.5714285714285714;
                        }
                    } else {
                        if ((double)x[0] <= 264.63999938964844) {
                            score[0] += 0.85869565217391308; score[2] += 0.14130434782608695;
                        } else {
                            score[0] += 0.68461538461538463; score[2] += 0.31538461538461537;
                        }
                    }
                }
            }
        } else {
            score[1] += 1.0;
        }
    }
}

static void uav_tree_8(const float *x, double *score) {
    if ((double)x[7] <= 1.5) {
        if ((double)x[1] <= 58.350000381469727) {
            if ((double)x[4] <= 0.13499999791383743) {
                if ((double)x[2] <= 32.15000057220459) {
                    if ((double)x[5] <= 0.04999999888241291) {
                        score[0] += 1.0;
                    } else {
                        if ((double)x[6] <= 0.064999999478459358) {
                            score[0] += 0.20000000000000001; score[2] += 0.80000000000000004;
                        } else {
                            score[2] += 1.0;
                        }
                    }
                } else {
                    score[1] += 1.0;
                }
            } else {
                if ((double)x[3] <= 28.430000305175781) {
                    if ((double)x[0] <= 239.44000244140625) {
                        if ((double)x[3] <= 10.204999923706055) {
                            score[0] += 0.44444444444444442; score[1] += 0.44444444444444442; score[2] += 0.1111111111111111;
                        } else {
                            score[1] += 0.97619047619047616; score[2] += 0.023809523809523808;
                        }
                    } else {
                        score[0] += 0.011811023622047244; score[1] += 0.023622047244094488; score[2] += 0.96456692913385822;
                    }
                } else {
                    if ((double)x[5] <= 16.305000305175781) {
                        score[1] += 1.0;
                    } else {
                        score[1] += 0.375; score[2] += 0.625;
                    }
                }
            }
        } else {
            if ((double)x[2] <= 27.800000667572021) {
                if ((double)x[3] <= 3.9950001239776611) {
                    if ((double)x[1] <= 58.649999618530273) {
                        score[2] += 1.0;
                    } else {
                        score[0] += 0.16666666666666666; score[2] += 0.83333333333333337;
                    }
                } else {
                    if ((double)x[3] <= 6.8650000095367432) {
                        if ((double)x[6] <= 1.3650000095367432) {
                            score[0] += 0.99618684461391804; score[2] += 0.0038131553860819827;
                        } else {
                            score[0] += 0.7142857142857143; score[2] += 0.2857142857142857;
                        }
                    } else {
                        score[2] += 1.0;
                    }
                }
            } else {
                score[1] += 1.0;
            }
        }
    } else {
        score[2] += 1.0;
    }
}

static void uav_tree_9(const float *x, double *score) {
    if ((double)x[2] <= 29.000000953674316) {
        if ((double)x[0] <= 302.82499694824219) {
            if ((double)x[4] <= 0.21500000357627869) {
                if ((double)x[5] <= 22.219999313354492) {
                    if ((double)x[5] <= -0.095000002533197403) {
                        if ((double)x[7] <= 1.5) {
                            score[0] += 0.9285714285714286; score[2] += 0.071428571428571425;
                        } else {
                            score[2] += 1.0;
                        }
                    } else {
                        if ((double)x[3] <= 3.9950000047683716) {
                            score[0] += 0.02564102564102564; score[2] += 0.97435897435897434;
                        } else {
                            score[0] += 0.94526034712950602; score[2] += 0.054739652870493989;
                        }
                    }
                } else {
                    if ((double)x[0] <= 295.91000366210938) {
                        if ((double)x[3] <= 4.2699999809265137) {
                            score[2] += 1.0;
                        } else {
                            score[0] += 0.56603773584905659; score[2] += 0.43396226415094341;
                        }
                    } else {
                        score[2] += 1.0;
                    }
                }
            } else {
                if ((double)x[7] <= 0.5) {
                    if ((double)x[4] <= 9.934999942779541) {
                        if ((double)x[1] <= 58.149999618530273) {
                            score[0] += 0.014925373134328358; score[2] += 0.9850746268656716;
                        } else {
                            score[0] += 0.89830508474576276; score[2] += 0.10169491525423729;
                        }
                    } else {
                        score[2] += 1.0;
                    }
                } else {
                    score[2] += 1.0;
                }
            }
        } else {
            if ((double)x[3] <= 4.3900001049041748) {
                if ((double)x[4] <= 0.034999999217689037) {
                    if ((double)x[6] <= 0.004999999888241291) {
                        score[2] += 1.0;
                    } else {
                        if ((double)x[2] <= 2.9499999284744263) {
                            score[2] += 1.0;
                        } else {
                            score[0] += 0.14285714285714285; score[2] += 0.8571428571428571;
                        }
                    }
                } else {
                    score[2] += 1.0;
                }
            } else {
                if ((double)x[4] <= 0.034999999217689037) {
                    if ((double)x[11] <= 1.5) {
                        score[2] += 1.0;
                    } else {
                        if ((double)x[5] <= 0.014999999664723873) {
                            score[0] += 0.076923076923076927; score[2] += 0.92307692307692313;
                        } else {
                            score[0] += 0.75; score[2] += 0.25;
                        }
                    }
                } else {
                    if ((double)x[1] <= 59.350000381469727) {
                        if ((double)x[1] <= 58.850000381469727) {
                            score[2] += 1.0;
                        } else {
                            score[0] += 0.22222222222222221; score[2] += 0.77777777777777779;
                        }
                    } else {
                        score[0] += 1.0;
                    }
                }
            }
        }
    } else {
        score[1] += 1.0;
    }
}

static void uav_tree_10(const float *x, double *score) {
    if ((double)x[3] <= 5.7249999046325684) {
        if ((double)x[6] <= -1.8849999308586121) {
            score[2] += 1.0;
        } else {
            if ((double)x[1] <= 58.350000381469727) {
                if ((double)x[5] <= 0.24499999731779099) {
                    if ((double)x[3] <= 4.6100001335144043) {
                        score[2] += 1.0;
                    } else {
                        if ((double)x[5] <= -0.044999999925494194) {
                            score[0] += 0.625; score[2] += 0.375;
                        } else {
                            score[0] += 1.0;
                        }
                    }
                } else {
                    if ((double)x[1] <= 58.149999618530273) {
                        if ((double)x[2] <= 3.5499999523162842) {
                            score[0] += 0.0054644808743169399; score[2] += 0.99453551912568305;
                        } else {
                            score[0] += 0.10526315789473684; score[2] += 0.89473684210526316;
                        }
                    } else {
                        if ((double)x[7] <= 2.5) {
                            score[0] += 0.66666666666666663; score[2] += 0.33333333333333331;
                        } else {
                            score[2] += 1.0;
                        }
                    }
                }
            } else {
                if ((double)x[5] <= -0.095000002533197403) {
                    if ((double)x[7] <= 1.5) {
                        score[0] += 1.0;
                    } else {
                        score[2] += 1.0;
                    }
                } else {
                    if ((double)x[5] <= 17.085000038146973) {
                        if ((double)x[7] <= 2.0) {
                            score[0] += 0.98265179677819092; score[1] += 0.0086741016109045874; score[2] += 0.0086741016109045874;
                        } else {
                            score[2] += 1.0;
                        }
                    } else {
                        if ((double)x[7] <= 2.0) {
                            score[0] += 0.9458333333333333; score[2] += 0.054166666666666669;
                        } else {
                            score[2] += 1.0;
                        }
                    }
                }
            }
        }
    } else {
        if ((double)x[2] <= 28.549999713897705) {
            if ((double)x[3] <= 6.7750000953674316) {
                if ((double)x[0] <= 302.739990234375) {
                    score[0] += 0.59999999999999998; score[2] += 0.40000000000000002;
                } else {
                    score[2] += 1.0;
                }
            } else {
                if ((double)x[2] <= 2.75) {
                    score[2] += 1.0;
                } else {
                    if ((double)x[4] <= 0.014999999664723873) {
                        if ((double)x[1] <= 58.5) {
                            score[2] += 1.0;
                        } else {
                            score[0] += 0.125; score[2] += 0.875;
                        }
                    } else {
                        score[2] += 1.0;
                    }
                }
            }
        } else {
            score[1] += 1.0;
        }
    }
}

static void uav_tree_11(const float *x, double *score) {
    if ((double)x[2] <= 30.499999523162842) {
        if ((double)x[7] <= 1.5) {
            if ((double)x[5] <= 18.470000267028809) {
                if ((double)x[11] <= 4.5) {
                    if ((double)x[0] <= 320.875) {
                        if ((double)x[4] <= 10.230000019073486) {
                            score[0] += 0.91947291361639827; score[2] += 0.080527086383601759;
                        } else {
                            score[2] += 1.0;
                        }
                    } else {
                        if ((double)x[1] <= 57.399999618530273) {
                            score[2] += 1.0;
                        } else {
                            score[0] += 0.66666666666666663; score[2] += 0.33333333333333331;
                        }
                    }
                } else {
                    score[0] += 1.0;
                }
            } else {
                if ((double)x[1] <= 58.450000762939453) {
                    if ((double)x[0] <= 293.46499633789062) {
                        if ((double)x[3] <= 5.875) {
                            score[0] += 0.095238095238095233; score[2] += 0.90476190476190477;
                        } else {
                            score[2] += 1.0;
                        }
                    } else {
                        score[2] += 1.0;
                    }
                } else {
                    if ((double)x[3] <= 3.5700000524520874) {
                        score[2] += 1.0;
                    } else {
                        if ((double)x[2] <= 1.800000011920929) {
                            score[0] += 0.83870967741935487; score[2] += 0.16129032258064516;
                        } else {
                            score[0] += 1.0;
                        }
                    }
                }
            }
        } else {
            score[2] += 1.0;
        }
    } else {
        score[1] += 1.0;
    }
}

static void uav_tree_12(const float *x, double *score) {
    if ((double)x[5] <= -0.10500000044703484) {
        if ((double)x[2] <= 69.199998378753662) {
            if ((double)x[1] <= 59.350000381469727) {
                if ((double)x[4] <= 0.034999999217689037) {
                    if ((double)x[6] <= -0.064999999478459358) {
                        score[2] += 1.0;
                    } else {
                        if ((double)x[4] <= 0.014999999664723873) {
                            score[2] += 1.0;
                        } else {
                            score[0] += 0.29411764705882354; score[2] += 0.70588235294117652;
                        }
                    }
                } else {
                    score[2] += 1.0;
                }
            } else {
                if ((double)x[7] <= 0.5) {
                    score[0] += 1.0;
                } else {
                    score[2] += 1.0;
                }
            }
        } else {
            score[1] += 1.0;
        }
    } else {
        if ((double)x[7] <= 1.5) {
            if ((double)x[6] <= -0.92500001192092896) {
                if ((double)x[6] <= -1.98499995470047) {
                    score[2] += 1.0;
                } else {
                    if ((double)x[4] <= 0.61499997973442078) {
                        score[0] += 1.0;
                    } else {
                        score[0] += 0.33333333333333331; score[2] += 0.66666666666666663;
                    }
                }
            } else {
                if ((double)x[4] <= 9.7300000190734863) {
                    if ((double)x[2] <= 29.850000858306885) {
                        if ((double)x[4] <= 0.12999999895691872) {
                            score[0] += 0.94240837696335078; score[2] += 0.057591623036649213;
                        } else {
                            score[0] += 0.6015625; score[2] += 0.3984375;
                        }
                    } else {
                        score[1] += 1.0;
                    }
                } else {
                    if ((double)x[4] <= 9.869999885559082) {
                        score[0] += 0.44444444444444442; score[2] += 0.55555555555555558;
                    } else {
                        score[2] += 1.0;
                    }
                }
            }
        } else {
            score[2] += 1.0;
        }
    }
}

static void uav_tree_13(const float *x, double *score) {
    if ((double)x[2] <= 29.300000667572021) {
        if ((double)x[12] <= 1.5) {
            if ((double)x[0] <= 297.6199951171875) {
                if ((double)x[1] <= 58.850000381469727) {
                    if ((double)x[3] <= 4.375) {
                        if ((double)x[0] <= 234.95500183105469) {
                            score[0] += 0.16666666666666666; score[2] += 0.83333333333333337;
                        } else {
                            score[2] += 1.0;
                        }
                    } else {
                        if ((double)x[4] <= 0.10000000149011612) {
                            score[0] += 0.75496688741721851; score[2] += 0.24503311258278146;
                        } else {
                            score[0] += 0.32214765100671139; score[2] += 0.67785234899328861;
                        }
                    }
                } else {
                    if ((double)x[11] <= 1.5) {
                        score[2] += 1.0;
                    } else {
                        if ((double)x[7] <= 1.5) {
                            score[0] += 0.98447606727037518; score[2] += 0.015523932729624839;
                        } else {
                            score[2] += 1.0;
                        }
                    }
                }
            } else {
                if ((double)x[1] <= 58.549999237060547) {
                    if ((double)x[3] <= 4.5099999904632568) {
                        score[2] += 1.0;
                    } else {
                        if ((double)x[7] <= 1.0) {
                            score[0] += 0.011363636363636364; score[2] += 0.98863636363636365;
                        } else {
                            score[2] += 1.0;
                        }
                    }
                } else {
                    if ((double)x[7] <= 2.0) {
                        if ((double)x[3] <= 5.375) {
                            score[0] += 1.0;
                        } else {
                            score[0] += 0.75; score[2] += 0.25;
                        }
                    } else {
                        score[2] += 1.0;
                    }
                }
            }
        } else {
            score[2] += 1.0;
        }
    } else {
        score[1] += 1.0;
    }
}

static void uav_tree_14(const float *x, double *score) {
    if ((double)x[11] <= 1.5) {
        if ((double)x[3] <= 51.380001068115234) {
            score[2] += 1.0;
        } else {
            score[1] += 1.0;
        }
    } else {
        if ((double)x[3] <= 5.820000171661377) {
            if ((double)x[0] <= 310.84999084472656) {
                if ((double)x[1] <= 58.649999618530273) {
                    if ((double)x[4] <= 0.044999999925494194) {
                        if ((double)x[3] <= 4.4600000381469727) {
                            score[2] += 1.0;
                        } else {
                            score[0] += 0.83333333333333337; score[2] += 0.16666666666666666;
                        }
                    } else {
                        if ((double)x[2] <= 1.3499999642372131) {
                            score[2] += 1.0;
                        } else {
                            score[0] += 0.10062893081761007; score[2] += 0.89937106918238996;
                        }
                    }
                } else {
                    if ((double)x[7] <= 1.5) {
                        if ((double)x[2] <= 209.25000619888306) {
                            score[0] += 0.9925611052072264; score[2] += 0.0074388947927736451;
                        } else {
                            score[1] += 1.0;
                        }
                    } else {
                        score[2] += 1.0;
                    }
                }
            } else {
                if ((double)x[4] <= 0.014999999664723873) {
                    if ((double)x[7] <= 1.5) {
                        if ((double)x[3] <= 3.0049998760223389) {
                            score[2] += 1.0;
                        } else {
                            score[0] += 1.0;
                        }
                    } else {
                        score[2] += 1.0;
                    }
                } else {
                    if ((double)x[3] <= 4.4200000762939453) {
                        score[2] += 1.0;
                    } else {
                        if ((double)x[3] <= 5.4149999618530273) {
                            score[0] += 0.75; score[2] += 0.25;
                        } else {
                            score[0] += 0.125; score[2] += 0.875;
                        }
                    }
                }
            }
        } else {
            if ((double)x[4] <= 9.7100000381469727) {
                if ((double)x[2] <= 29.000000953674316) {
                    if ((double)x[3] <= 6.8350000381469727) {
                        score[0] += 0.7142857142857143; score[2] += 0.2857142857142857;
                    } else {
                        if ((double)x[7] <= 1.0) {
                            score[0] += 0.026315789473684209; score[2] += 0.97368421052631582;
                        } else {
                            score[2] += 1.0;
                        }
                    }
                } else {
                    score[1] += 1.0;
                }
            } else {
                score[2] += 1.0;
            }
        }
    }
}

// Predict the class index (0 = NORMAL, 1 = CONSTRAINED, 2 = SUSPICIOUS).
// If `scores_out` is not NULL it receives the averaged class probabilities.
static int uav_predict(const float *x, float *scores_out) {
    double score[UAV_N_CLASSES] = {0};
    uav_tree_0(x, score);
    uav_tree_1(x, score);
    uav_tree_2(x, score);
    uav_tree_3(x, score);
    uav_tree_4(x, score);
    uav_tree_5(x, score);
    uav_tree_6(x, score);
    uav_tree_7(x, score);
    uav_tree_8(x, score);
    uav_tree_9(x, score);
    uav_tree_10(x, score);
    uav_tree_11(x, score);
    uav_tree_12(x, score);
    uav_tree_13(x, score);
    uav_tree_14(x, score);
    int best = 0;
    for (int k = 1; k < UAV_N_CLASSES; k++) if (score[k] > score[best]) best = k;
    if (scores_out) {
        for (int k = 0; k < UAV_N_CLASSES; k++) scores_out[k] = (float)(score[k] / 15.0);
    }
    return best;
}

// Example rows (real recorded seconds, one per class) for the sketch's start-up self-test
#define UAV_N_DEMO 3
static const char *UAV_DEMO_EXPECTED[UAV_N_DEMO] = {
    "NORMAL", "CONSTRAINED", "SUSPICIOUS"
};
static const char *UAV_DEMO_ROWS[UAV_N_DEMO] = {
    "297.73,58.8,1.5,5.08,0.02,9.18,-0.0,0,0,0.0,ATTITUDE,LOITER,3D_FIX",
    "151.67,59.8,2130.3,35.04,0.02,0.12,-0.02,0,0,0.0,ATTITUDE,LOITER,3D_FIX",
    "363.63,55.3,1.7,0.0,5.11,89.92,-3.96,0,0,0.0,ATTITUDE,LOITER,3D_FIX",
};

static const char *uav_label(int idx) {
    return (idx >= 0 && idx < UAV_N_CLASSES) ? UAV_CLASS_NAMES[idx] : "?";
}
