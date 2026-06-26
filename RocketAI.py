import math
import numpy as np
import warnings

class RocketOptimizer:
    def __init__(self, material, max_volume, force_material=False):
        self.max_volume = max_volume
        self.force_material = force_material
        # Initial placeholder Chamber properties (will be updated dynamically)
        self.Pc = 20e6       # Pa (20 MPa)
        self.Tc = 3300.0     # K 
        self.gamma = 1.22
        self.MW = 0.022      # kg/mol
        self.R = 8314.46 / (self.MW * 1000) # J/(kg*K)
        self.Pe_ambient = 101325 # Pa (Sea level)

        self.safety_factor = 1.5

        
        self.materials = {
            "steel": {"density": 7850, "max_op_temp": 1100, "yield_strength": 800e6},
            "copper": {"density": 8960, "max_op_temp": 1000, "yield_strength": 250e6},
            "aluminum": {"density": 2700, "max_op_temp": 600, "yield_strength": 400e6},
            "titanium": {"density": 4500, "max_op_temp": 1200, "yield_strength": 900e6},
            "inconel": {"density": 8470, "max_op_temp": 1300, "yield_strength": 1100e6},
            "carbon-carbon": {"density": 1800, "max_op_temp": 3500, "yield_strength": 300e6},
            "tungsten": {"density": 19300, "max_op_temp": 3400, "yield_strength": 1000e6},
        }

        self.material_name = material.lower()
        if self.material_name not in self.materials:
            print(f"Warning: Material '{self.material_name}' not found. Defaulting to steel.")
            self.material_name = "steel"
            
        self.mat = self.materials[self.material_name]
            
        self.propellants = {
            "rp-1/lox": {
                "desc": "Kerosene & Liquid Oxygen (RP-1/LOX)",
                "Tc_approx": 3500.0,
                "gamma": 1.22,
                "MW": 0.022  # kg/mol
            },
            "lh2/lox": {
                "desc": "Liquid Hydrogen & Liquid Oxygen (LH2/LOX)",
                "Tc_approx": 3000.0,
                "gamma": 1.20,
                "MW": 0.012  # kg/mol
            },
            "ch4/lox": {
                "desc": "Liquid Methane & Liquid Oxygen (CH4/LOX)",
                "Tc_approx": 3400.0,
                "gamma": 1.21,
                "MW": 0.018  # kg/mol
            },
            "mmh/nto": {
                "desc": "Monomethylhydrazine & Nitrogen Tetroxide (MMH/NTO)",
                "Tc_approx": 3100.0,
                "gamma": 1.23,
                "MW": 0.021  # kg/mol
            }
        }
        
    def set_propellant(self, prop_name):
      
        prop_name = prop_name.lower()
        if prop_name not in self.propellants:
            print(f"Warning: Propellant '{prop_name}' not found. Defaulting to RP-1/LOX.")
            prop_name = "rp-1/lox"
            
        prop_data = self.propellants[prop_name]
        self.Tc = prop_data["Tc_approx"]
        self.gamma = prop_data["gamma"]
        self.MW = prop_data["MW"]
        
       
        self.R = 8.31446 / self.MW 
        
        print(f"\nLoaded Propellant: {prop_data['desc']}")
        print(f"Estimated Combustion Temp (Tc): {self.Tc:.0f} K")
        print(f"Specific Heat Ratio (gamma): {self.gamma:.2f}")
        print(f"Specific Gas Constant (R): {self.R:.2f} J/(kg*K)\n")
        
        self.check_and_switch_material()

    def check_and_switch_material(self):
        if getattr(self, "force_material", False):
            print(f"Force material flag is ON. Sticking with {self.material_name.capitalize()}.")
            return
            
       
        base_Tw_est = 1000 + 150 * (self.Tc / 3300.0) 
        margin = 50 # K
        
        if base_Tw_est > (self.mat["max_op_temp"] - margin):
           
            available_alts = [m for m, props in self.materials.items() if base_Tw_est <= (props["max_op_temp"] - margin)]
            
            if available_alts:
               
                best_alt = min(available_alts, key=lambda m: self.materials[m]["density"])
                print(f"Material switched from {self.material_name.capitalize()} ({self.mat['max_op_temp']} K) "
                      f"to {best_alt.capitalize()} ({self.materials[best_alt]['max_op_temp']} K) "
                      f"to withstand baseline wall temperature ~{base_Tw_est:.0f} K.")
                self.material_name = best_alt
                self.mat = self.materials[best_alt]
            else:
                print(f"Warning: No material can survive the baseline wall temperature of ~{base_Tw_est:.0f} K! "
                      f"Highest available is {max(self.materials.values(), key=lambda x: x['max_op_temp'])['max_op_temp']} K.")
        else:
            print(f"Thermal survivability baseline confirmed for {self.material_name.capitalize()}.")

    def solve_mach_area_vectorized(self, epsilon_arr, gamma):
        
        M_low = np.full(epsilon_arr.shape, 1.0001)
        M_high = np.full(epsilon_arr.shape, 10.0)
        
        p = (gamma + 1) / (2 * (gamma - 1))
        c1 = 2 / (gamma + 1)
        c2 = (gamma - 1) / 2
        
        for _ in range(30):
            M_mid = (M_low + M_high) / 2.0
            eps_mid = (1.0 / M_mid) * (c1 * (1 + c2 * M_mid**2))**p
            
            mask = eps_mid < epsilon_arr
            M_low = np.where(mask, M_mid, M_low)
            M_high = np.where(~mask, M_mid, M_high)
            
        return (M_low + M_high) / 2.0

    def evaluate_population(self, pop):
       
        rt = pop[:, 0]
        epsilon = pop[:, 1]
        theta_deg = pop[:, 2]
        
        theta_rad = np.deg2rad(theta_deg)
        re = rt * np.sqrt(epsilon)
        
      
        L = np.maximum((re - rt) / np.tan(np.maximum(theta_rad, 1e-4)), 1e-6)
        
      
        gamma = self.gamma
        R = self.R
        Tc = self.Tc
        Pc = self.Pc
        
        At = np.pi * rt**2
        Ae = np.pi * re**2
        
       
        rho_c = Pc / (R * Tc)
        
        pr_crit = ((gamma + 1) / 2) ** (gamma / (gamma - 1))
        choked_mask = (Pc / self.Pe_ambient) > pr_crit
        
       
        v_sound_c = np.sqrt(gamma * R * Tc)
        gamma_factor = ((2/(gamma+1)) ** ((gamma+1)/(2*(gamma-1))))
        mdot_choked = At * rho_c * v_sound_c * gamma_factor
        
        mdot = np.where(choked_mask, mdot_choked, 1e-9)

    
        Me = self.solve_mach_area_vectorized(epsilon, gamma)
        
      
        temp_ratio = 1.0 + ((gamma - 1) / 2.0) * Me**2
        Te = Tc / temp_ratio
        Pe = Pc / (temp_ratio ** (gamma / (gamma - 1)))
        
        Ve = Me * np.sqrt(gamma * R * Te)
        
        
        lambda_div = (1.0 + np.cos(theta_rad)) / 2.0
        eta_viscous = 0.98  # boundary layer friction
        eta_combustion = 0.98 # incomplete combustion
        
        
        Ve_actual = Ve * lambda_div * eta_viscous * eta_combustion
        
       
        pressure_thrust = (Pe - self.Pe_ambient) * Ae
        momentum_thrust = mdot * Ve_actual
        thrust = momentum_thrust + pressure_thrust
        
       
        Ve_ideal_ambient = np.sqrt(2 * gamma * R * Tc / (gamma-1) * (1 - (self.Pe_ambient/Pc)**((gamma-1)/gamma)))
        ideal_thrust_ambient = mdot * Ve_ideal_ambient
        eta_total = np.clip(thrust / np.maximum(ideal_thrust_ambient, 1e-9), 0.0, 1.0)
        
    
        T_gas_avg = (Tc + Te) / 2.0
        q_flux_factor = (mdot / At) ** 0.8  # Bartz correlation scaling proxy
        Tw_coolant = 400.0

        recompute = True
        while recompute:
            recompute = False

          
            t_req = (self.Pc * rt) / (self.mat["yield_strength"] / self.safety_factor)
            t_wall = np.maximum(t_req, 1e-5) # enforce minimum logical thickness

    
            R_to = rt + t_wall
            R_eo = re + t_wall
            V_outer = (np.pi * L / 3.0) * (R_eo**2 + R_eo * R_to + R_to**2)
            V_inner = (np.pi * L / 3.0) * (re**2 + re * rt + rt**2)
            V_used = np.maximum(V_outer - V_inner, 1e-9)
            
            mass = V_used * self.mat["density"]

            
            thermal_resistance = t_wall * 5000.0 # arbitrary scaling to simulate material resistance
            Tw = Tw_coolant + (T_gas_avg - Tw_coolant) * (1.0 - np.exp(-thermal_resistance * q_flux_factor / 1e5))
 
            Tw = np.clip(Tw, 300, Tc)

           
            if not getattr(self, "force_material", False):
                Tw_est = np.median(Tw)
                margin = 50.0  # safety margin
                
                if Tw_est > (self.mat["max_op_temp"] - margin):
                   
                    valid_mats = [m for m, props in self.materials.items() if props["max_op_temp"] > Tw_est + margin]
                    
                    if valid_mats:
                  
                        best_mat = min(valid_mats, key=lambda m: self.materials[m]["density"])
                        if best_mat != self.material_name:
                            print(f"\nMaterial switched from {self.material_name.capitalize()} ({self.mat['max_op_temp']} K) "
                                  f"to {best_mat.capitalize()} ({self.materials[best_mat]['max_op_temp']} K) "
                                  f"to withstand wall temperature ~{Tw_est:.0f} K")
                            self.material_name = best_mat
                            self.mat = self.materials[best_mat]
                            
                            recompute = True
                            continue
                    else:
                        if not getattr(self, "material_warning_reported", False):
                            print(f"\nWarning: No material can fully survive the estimated wall temperature of ~{Tw_est:.0f} K! "
                                  f"Highest available is {max(self.materials.values(), key=lambda x: x['max_op_temp'])['max_op_temp']} K.")
                            self.material_warning_reported = True

           
            fitness = np.copy(thrust)
            penalties = np.zeros_like(fitness)
            
        
            pen_eps = np.maximum(5 - epsilon, 0)**2 + np.maximum(epsilon - 40, 0)**2
            penalties += pen_eps * 1e4
            
            pen_theta = np.maximum(10 - theta_deg, 0)**2 + np.maximum(theta_deg - 18, 0)**2
            penalties += pen_theta * 1e4
            
            pen_rt = np.maximum(0.01 - rt, 0)**2
            penalties += pen_rt * 1e6
            
          
            vol_err = np.abs(V_used - self.max_volume) / self.max_volume
           
            penalties += (vol_err**2) * 1e5
            
           
            pen_eta = np.maximum(0.85 - eta_total, 0)**2
            penalties += pen_eta * 1e5
            
           
            penalties += np.maximum(0 - L, 0) * 1e6
            
     
            Tw_margin = self.mat["max_op_temp"] - Tw
            penalties += np.maximum(-Tw_margin, 0)**2 * 1e4
            
          
            fitness = (thrust / 1000.0) - penalties
        
        return {
            "fitness": fitness,
            "thrust": thrust,
            "Me": Me,
            "Pe": Pe,
            "Te": Te,
            "Ve_actual": Ve_actual,
            "mdot": mdot,
            "pressure_thrust": pressure_thrust,
            "t_wall": t_wall,
            "Tw": Tw,
            "V_used": V_used,
            "mass": mass,
            "eta_total": eta_total,
            "L": L,
            "re": re,
            "vol_err": vol_err
        }


def run_ai_optimizer(material, max_volume, propellant, force_material=False):
    try:
        opt = RocketOptimizer(material, max_volume, force_material)
        opt.set_propellant(propellant)
    except Exception as e:
        print(f"Error: {e}")
        return
        
    pop_size = 500
    epochs = 300
    

    pop = np.zeros((pop_size, 3))
    pop[:, 0] = np.random.uniform(0.05, 0.4, pop_size)
    pop[:, 1] = np.random.uniform(5.0, 40.0, pop_size)
    pop[:, 2] = np.random.uniform(10.0, 18.0, pop_size)
    
    best_candidate = None
    best_fitness = -np.inf
    best_stats = None
    
    warnings.filterwarnings('ignore')
    
    for epoch in range(epochs):
        stats = opt.evaluate_population(pop)
        fitness = stats["fitness"]
        
        idx = np.argsort(fitness)[::-1]
        pop = pop[idx]
        for key in stats:
            if isinstance(stats[key], np.ndarray):
                stats[key] = stats[key][idx]
                
        if fitness[0] > best_fitness:
            best_fitness = fitness[0]
            best_candidate = pop[0].copy()
            best_stats = {k: stats[k][0] for k in stats}
            
        n_elite = int(0.1 * pop_size)
        parents = pop[:int(0.5 * pop_size)] 
        
        offspring = np.zeros((pop_size - n_elite, 3))
        
        # Crossover
        p1_idx = np.random.randint(0, len(parents), len(offspring))
        p2_idx = np.random.randint(0, len(parents), len(offspring))
        crossover_mask = np.random.rand(len(offspring), 3) > 0.5
        offspring = np.where(crossover_mask, parents[p1_idx], parents[p2_idx])
        
        mutation_rate = 0.2
        mutation_mask = np.random.rand(*offspring.shape) < mutation_rate
        scales = np.array([0.05, 5.0, 2.0]) 
        noise = np.random.normal(0, scales, offspring.shape)
        offspring += mutation_mask * noise
        
        offspring[:, 0] = np.maximum(offspring[:, 0], 0.01)    # rt > 0.01m
        offspring[:, 1] = np.maximum(offspring[:, 1], 1.1)     # eps > 1.1
        offspring[:, 2] = np.clip(offspring[:, 2], 1.0, 45.0)  # theta between 1 and 45
        
        pop = np.vstack((pop[:n_elite], offspring))

    warnings.filterwarnings('default')

    if best_stats is None:
        print("Optimization failed to find a valid configuration.")
        return

    rt = best_candidate[0]
    eps = best_candidate[1]
    theta = best_candidate[2]

    print("\n=== FINAL AI-OPTIMIZED DESIGN ===")
    print(f"Material: {opt.material_name.capitalize()}")
    print(f"Throat Radius (Rt): {rt:.4f} m")
    print(f"Exit Radius (Re): {best_stats['re']:.4f} m")
    print(f"Nozzle Length (L): {best_stats['L']:.4f} m")
    print(f"Exit Angle (theta): {theta:.2f} deg")
    print(f"Expansion Ratio (epsilon): {eps:.2f}")
    
    print("\n--- Thermodynamics & Flow ---")
    print(f"Exit Mach Number (Me): {best_stats['Me']:.2f}")
    print(f"Exit Pressure (Pe): {best_stats['Pe']:.2f} Pa")
    print(f"Exit Temperature (Te): {best_stats['Te']:.2f} K")
    print(f"Mass Flow Rate: {best_stats['mdot']:.2f} kg/s")
    print(f"Pressure Thrust Contrib.: {best_stats['pressure_thrust']:.2f} N")
    print(f"Total Thrust: {best_stats['thrust']:.2f} N")
    print(f"Total Efficiency (eta): {best_stats['eta_total']*100:.2f} %")
    
    print("\n--- Structural & Material ---")
    print(f"Calculated Wall Temperature (Tw): {best_stats['Tw']:.0f} K")
    print(f"Required Minimum Thickness: {best_stats['t_wall']*1000:.2f} mm")
    print(f"Total Nozzle Mass: {best_stats['mass']:.2f} kg")
    print(f"Volume Used mismatch: {best_stats['vol_err']*100:.2f}%")
    
    print("\nValidation:")
   
    warnings_found = False
    
    if best_stats['vol_err'] > 0.05:
        print(f"- WARNING: Volume utilization mismatch is greater than 5% ({best_stats['vol_err']*100:.1f}%).")
        warnings_found = True
    if best_stats['Tw'] > opt.mat["max_op_temp"]:
        print(f"- WARNING: Wall temperature ({best_stats['Tw']:.0f} K) exceeds {opt.material_name.capitalize()} operational limit ({opt.mat['max_op_temp']} K).")
        warnings_found = True
    if best_stats['eta_total'] < 0.75:
        print(f"- WARNING: Total efficiency is unusually low ({best_stats['eta_total']*100:.1f}%).")
        warnings_found = True

    if not warnings_found:
        print("- All thermodynamic, structural, geometric, and material constraints successfully satisfied.")
    else:
        print("- Optimization complete, but with minor feasible constraints/warnings noted above.")

if __name__ == "__main__":
    print("\nAvailable Propellants: rp-1/lox, lh2/lox, ch4/lox, mmh/nto")
    prop_input = input("Enter propellant combination: ")
    print("\nAvailable Materials: steel, copper, aluminum, titanium, inconel, carbon-carbon, tungsten")
    mat_input = input("Enter material name: ")
    try:
        vol_input = float(input("Enter maximum material volume (m^3): "))
        force_input = input("Force this material choice? (y/n): ").strip().lower()
        force_material = force_input == 'y'
        run_ai_optimizer(mat_input, vol_input, prop_input, force_material)
    except ValueError:
        print("Invalid volume input.")

