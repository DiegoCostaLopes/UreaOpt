import numpy as np
from scipy.optimize import root_scalar
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

np.set_printoptions(legacy="1.25")

def NPV(WACC, CAPEX, FCF, n):
    return -CAPEX + sum(FCF/(1+WACC)**t for t in range(1,n+1))

rng = np.random.default_rng(seed=42)

# Assumptions

CAPEX_base = 368.7
price_urea_base = 380
price_power = 100
price_biomass = 4.5
number_of_periods = 20
WACC = 0.10

number_of_simulations = 10000
CAPEX_list = rng.triangular(CAPEX_base*0.75, CAPEX_base, CAPEX_base*1.5, size=number_of_simulations)
price_urea_list = rng.triangular(300, price_urea_base, 500, size=number_of_simulations)
# price_urea_list = rng.normal(438, 129, size=number_of_simulations)


# Other data required

operational_hours = 8585
urea_total = 300475         # t/y
biomass_total = 540490      # t/y
biomass_total_energy = 20.07 * urea_total # GJ
power_imports = 11709       # kW
fixed_cost_percentage = 0.04
transport_price = 6.36 / 5.5 * 2# average price per km, BRL 6.36 per km, with back and forth trips
truck_capacity = 40 # tons per truck, bi-train truck
price_per_km_ton = transport_price / truck_capacity
average_distance = 100
price_transport = price_per_km_ton*average_distance

# calculations

IRR_list = []
for CAPEX, price_urea in zip(CAPEX_list, price_urea_list):
    power_total = power_imports * operational_hours / 1000 # MWh
    OPEX_biomass = biomass_total_energy * price_biomass / 1e6
    OPEX_power = power_total * price_power / 1e6
    OPEX_fixed = CAPEX * fixed_cost_percentage
    OPEX_transport_biomass = biomass_total * price_transport / 1e6
    OPEX_transport_urea = urea_total * price_transport / 1e6
    OPEX = OPEX_biomass + OPEX_power + OPEX_fixed + OPEX_transport_biomass + OPEX_transport_urea

    revenue_urea = urea_total * price_urea / 1e6
    FCF = revenue_urea - OPEX

    # print("FCF = ", FCF)
    # print("NPV = ", NPV(WACC, CAPEX_base, FCF, number_of_periods))

    try:
        IRR = root_scalar(NPV, x0=0.12, bracket=(-0.5,5), args=(CAPEX, FCF, number_of_periods), method="brentq").root
    except:
        IRR = -0.5

    IRR_list.append(IRR*100)


fig = plt.figure(figsize=(12,4))
axs = fig.subplots(1, 2, sharex=True, sharey=False)


axs[0].hist(IRR_list, bins=50, density=True,histtype="step")

xmin, xmax = axs[0].get_xlim()
x = np.linspace(xmin, xmax, 100)
mu, std = norm.fit(IRR_list)
p = norm.pdf(x, mu, std)
axs[0].plot(x, p, color='darkgreen', linestyle="dashed", linewidth=1.5, label='Normal Fit')
axs[0].set_xlabel("IRR (%)")
axs[0].set_title("Probability")

count, bins, patches = axs[1].hist(IRR_list, bins=50, density=True, cumulative=True, histtype="step")
minimum_IRR = 10
probability = 1- count[bins[1:]>minimum_IRR][0]
print(f"Probability of IRR being higher than {minimum_IRR}: {probability}")

minimum_IRR = 12
probability = 1 - count[bins[1:]>minimum_IRR][0]
print(f"Probability of IRR being higher than {minimum_IRR}: {probability}")

minimum_IRR = 14
probability = 1 - count[bins[1:]>minimum_IRR][0]
print(f"Probability of IRR being higher than {minimum_IRR}: {probability}")

fig.suptitle("Monte carlo simulation - 10,000 iterations")
axs[1].set_title("Cumulative")
axs[1].set_xlabel("IRR (%)")
plt.savefig("histogram_IRR", dpi=600)
