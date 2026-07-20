import numpy as np
import pandas as pd

def generate_extrusion_data(n_samples=10000):
    np.random.seed(42)

    # input variables
    rpm          = np.random.uniform(15, 45, n_samples)
    chiller_temp = np.random.uniform(5, 25, n_samples)     # Coolant setpoint (°C)
    vacuum       = np.random.uniform(100, 400, n_samples)  # Absolute pressure (mbar)
    tfm          = np.random.uniform(65, 78, n_samples)    # Total Fatty Matter (%)
    moisture     = np.random.uniform(10, 16, n_samples)    # Moisture content (%)
    plodder_temp = np.random.uniform(35, 55, n_samples)    # Plodder barrel temp (°C)
    ambient_temp = np.random.normal(35, 2, n_samples)      # Factory floor ambient temp (°C)

    # Specific energy calculations (kWh/ton)
    sme = 0.5 * (rpm ** 1.3)                               # Mechanical energy from screw shear
    cooling_load = 0.6 * (plodder_temp - chiller_temp)     # Thermodynamic cooling load
    delta_t = ambient_temp - chiller_temp                  # Refrigeration lift
    cop = np.clip(8.0 - 0.15 * delta_t, 2.0, 8.0)          # Linear COP-vs-lift curve
    compressor_energy = cooling_load / cop
    energy_kwh_ton = sme + compressor_energy + np.random.normal(0, 2, n_samples)

    # Hardness (penetrometer units, ASTM D1321 convention: 1 unit = 0.1mm penetration)
    # Higher value = deeper penetration = softer. Real acceptable range ~30-100 units (3-10mm actual),
    # preferred 40-75. Do NOT call this "mm" -- 44 units is 4.4mm, not 44mm (that would be absurd for a soap bar).
    hardness_units = (-70.5 + 0.75*tfm + 1.3*moisture + 1.25*plodder_temp 
                      + np.random.normal(0, 3, n_samples))

    # Defect risk (logistic curve bounded 0-100%)
    delta_t_quench = plodder_temp - chiller_temp
    thermal_stress = 0.05 * (delta_t_quench ** 2)
    void_stress = 0.05 * vacuum
    z = (thermal_stress + void_stress - 60) / 20
    defect_risk = np.clip(100 / (1 + np.exp(-z)) + np.random.normal(0, 2, n_samples), 0, 100)

    # Assemble dataset
    return pd.DataFrame({
        'TFM_pct': tfm, 'Moisture_pct': moisture, 'Screw_RPM': rpm,
        'Vacuum_mbar': vacuum, 'Chiller_Temp_C': chiller_temp, 'Plodder_Temp_C': plodder_temp,
        'Ambient_Temp_C': ambient_temp,
        'Hardness_units': hardness_units, 'Energy_kWh_ton': energy_kwh_ton, 'Defect_Risk_pct': defect_risk
    })

if __name__ == "__main__":
    df_factory = generate_extrusion_data(10000)
    print(df_factory.describe().round(2))