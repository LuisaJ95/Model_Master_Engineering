# %%
"""
EXPERIMENTO 1: Diseño Factorial Completo 2²
Sensibilidad del Beneficio ante Costos Operativos y Penalizaciones

Objetivo: Determinar cómo el costo de transporte y la penalidad por desperdicio 
afectan la rentabilidad del sistema, identificando si existe un "efecto de sustitución".

Pregunta de investigación: ¿En qué medida la interacción entre el costo de transporte 
propio y la penalidad por desperdicio de alimento condiciona la rentabilidad del sistema?

Factores:
- Factor A: Costo de transporte propio (ctrans) - Bajo vs. Alto
- Factor B: Penalidad por destrucción (pi) - Bajo vs. Alto

Variables de Respuesta:
- Y1: Beneficio Neto Total (Función Objetivo Z)
- Y2: Cantidad total de alimento destruido (wr)
"""

import gurobipy as gp
from gurobipy import GRB
import json
import numpy as np
import pandas as pd
from itertools import product
import time
from copy import deepcopy
import sys
import os

# Instance JSON files live in the Instances/ folder next to this script
INSTANCE_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd(),
    'Instances')


class FoodDonationOptimizer:
    """
    Optimizer for food donation network with direct and indirect routes.
    
    Direct routes: Origin -> Food Bank (same day)
    Indirect routes: Client -> Distribution Center -> Food Bank (two days)
    """
    
    def __init__(self, env):
        """Initialize optimizer with Gurobi environment."""
        self.env = env
        self.model = None
        
        # Data attributes
        self.requirements = []
        self.requirements_dict = {}
        self.R_direct = []
        self.R_indirect = []
        self.T = []
        self.B = []
        self.P = []
        
        # Parameters
        self.beta = 0
        self.pi = 0
        self.c_trans = 0
        self.alpha = 0
        self.product_costs = {}
        self.food_bank_capacity = {}
        self.transport_capacity = {}
        
        # Decision variables
        self.y_deliv = {}
        self.x_out = {}
        self.y_pickup = {}
        self.w = {}
        
    def __enter__(self):
        """Enter context manager."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit context manager and dispose model."""
        if self.model is not None:
            self.model.dispose()
        return False
    
    def load_data_from_json(self, json_file):
        """Load instance data from JSON file."""
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Load requirements and classify them
        self.requirements = data['requirements']
        
        # Create dictionary for O(1) lookup
        for req in self.requirements:
            self.requirements_dict[req['id']] = req
        
        for req in self.requirements:
            req_id = req['id']
            origin_type = req['origin_type']
            
            if origin_type in ['Manufacturing', 'DistributionCenter']:
                self.R_direct.append(req_id)
            else:
                self.R_indirect.append(req_id)
        
        # Load sets
        self.T = list(range(
            data['planning_horizon']['start_period'],
            data['planning_horizon']['end_period'] + 1
        ))
        self.B = data['sets']['food_banks']
        self.P = data['sets']['products']
        
        # Load parameters
        params = data['parameters']
        self.beta = params['beta_1']
        self.pi = params['pi_penalty']
        self.c_trans = params['c_trans']
        self.alpha = params['alpha_outsource']
        self.product_costs = params['product_costs']
        self.food_bank_capacity = params['food_bank_capacity']
        
        # Transport capacity
        trans_cap = params['transport_capacity_per_period']
        self.transport_capacity = {t: trans_cap for t in self.T}
    
    def _get_requirement_by_id(self, req_id):
        """Helper function to get requirement data by ID."""
        return self.requirements_dict.get(req_id)
    
    def build_model(self):
        """Build the optimization model."""
        self.model = gp.Model("FoodDonationOptimization", env=self.env)
        self._create_variables()
        self._set_objective()
        self._add_constraints()
        self.model.update()
    
    def _create_variables(self):
        """Create all decision variables."""
        # Variables for DIRECT requirements
        for r in self.R_direct:
            req = self._get_requirement_by_id(r)
            l_r = req['release_date']
            e_r = req['expiration_date']
            
            for t in range(l_r, e_r + 1):
                self.y_deliv[r, t] = self.model.addVar(
                    lb=0, vtype=GRB.CONTINUOUS, name=f"y_deliv_D_{r}_{t}"
                )
                self.x_out[r, t] = self.model.addVar(
                    lb=0, vtype=GRB.CONTINUOUS, name=f"x_out_{r}_{t}"
                )
        
        # Variables for INDIRECT requirements
        for r in self.R_indirect:
            req = self._get_requirement_by_id(r)
            l_r = req['release_date']
            e_r = req['expiration_date']
            
            for t in range(l_r, e_r):
                self.y_pickup[r, t] = self.model.addVar(
                    lb=0, vtype=GRB.CONTINUOUS, name=f"y_pickup_{r}_{t}"
                )
            
            for t in range(l_r + 1, e_r + 1):
                self.y_deliv[r, t] = self.model.addVar(
                    lb=0, vtype=GRB.CONTINUOUS, name=f"y_deliv_I_{r}_{t}"
                )
        
        # Waste variables
        for r in self.R_direct + self.R_indirect:
            self.w[r] = self.model.addVar(lb=0, vtype=GRB.CONTINUOUS, name=f"w_{r}")
    
    def _set_objective(self):
        """Set the objective function to maximize net benefit."""
        product_benefit_terms = []
        transport_benefit_terms = []
        transport_cost_terms = []
        outsource_cost_terms = []
        
        # Direct requirements
        for r in self.R_direct:
            req = self._get_requirement_by_id(r)
            product = req['product']
            c_prod = self.product_costs.get(product, 0)
            dist = req['distance']
            l_r = req['release_date']
            e_r = req['expiration_date']
            
            for t in range(l_r, e_r + 1):
                # Tax benefit on products
                product_benefit_terms.append(self.beta * c_prod * self.y_deliv[r, t])
                product_benefit_terms.append(self.beta * c_prod * self.x_out[r, t])
                
                # Tax benefit on transport
                transport_benefit_terms.append(self.beta * self.c_trans * dist * self.y_deliv[r, t])
                transport_benefit_terms.append(self.beta * self.c_trans * dist * self.alpha * self.x_out[r, t])
                
                # Transport costs
                transport_cost_terms.append(self.c_trans * dist * self.y_deliv[r, t])
                
                # Outsourcing costs
                outsource_cost_terms.append(self.alpha * self.c_trans * dist * self.x_out[r, t])
        
        # Indirect requirements
        for r in self.R_indirect:
            req = self._get_requirement_by_id(r)
            product = req['product']
            c_prod = self.product_costs.get(product, 0)
            dist_indir = req['dist_indirect']
            l_r = req['release_date']
            e_r = req['expiration_date']
            
            for t in range(l_r + 1, e_r + 1):
                # Tax benefit on products
                product_benefit_terms.append(self.beta * c_prod * self.y_deliv[r, t])
                
                # Tax benefit on transport
                transport_benefit_terms.append(self.beta * self.c_trans * dist_indir * self.y_deliv[r, t])
                
                # Transport costs
                transport_cost_terms.append(self.c_trans * dist_indir * self.y_deliv[r, t])
        
        # Waste penalties
        waste_terms = [self.pi * self.w[r] for r in self.R_direct + self.R_indirect]
        
        # Combine all components
        obj = (
            gp.quicksum(product_benefit_terms) +
            gp.quicksum(transport_benefit_terms) -
            gp.quicksum(transport_cost_terms) -
            gp.quicksum(outsource_cost_terms) -
            gp.quicksum(waste_terms)
        )
        
        self.model.setObjective(obj, GRB.MAXIMIZE)
    
    def _add_constraints(self):
        """Add all constraints to the model."""
        # Flow conservation for DIRECT requirements
        for r in self.R_direct:
            req = self._get_requirement_by_id(r)
            q_r = req['quantity']
            l_r = req['release_date']
            e_r = req['expiration_date']
            
            self.model.addConstr(
                gp.quicksum(self.y_deliv[r, t] + self.x_out[r, t] for t in range(l_r, e_r + 1)) + self.w[r] == q_r,
                name=f"flow_direct_{r}"
            )
        
        # Flow conservation for INDIRECT requirements
        for r in self.R_indirect:
            req = self._get_requirement_by_id(r)
            q_r = req['quantity']
            l_r = req['release_date']
            e_r = req['expiration_date']
            
            self.model.addConstr(
                gp.quicksum(self.y_deliv[r, t] for t in range(l_r + 1, e_r + 1)) + self.w[r] == q_r,
                name=f"flow_indirect_{r}"
            )
        
        # Food bank receiving capacity
        direct_reqs_by_bank = {j: [] for j in self.B}
        indirect_reqs_by_bank = {j: [] for j in self.B}
        
        for r in self.R_direct:
            req = self._get_requirement_by_id(r)
            dest = req['destination']
            if dest in direct_reqs_by_bank:
                direct_reqs_by_bank[dest].append(r)
        
        for r in self.R_indirect:
            req = self._get_requirement_by_id(r)
            dest = req['destination']
            if dest in indirect_reqs_by_bank:
                indirect_reqs_by_bank[dest].append(r)
        
        for j in self.B:
            cap_j = self.food_bank_capacity.get(j, 0)
            
            for t in self.T:
                deliveries = []
                
                for r in direct_reqs_by_bank[j]:
                    req = self._get_requirement_by_id(r)
                    l_r = req['release_date']
                    e_r = req['expiration_date']
                    if l_r <= t <= e_r:
                        deliveries.append(self.y_deliv[r, t] + self.x_out[r, t])
                
                for r in indirect_reqs_by_bank[j]:
                    req = self._get_requirement_by_id(r)
                    l_r = req['release_date']
                    e_r = req['expiration_date']
                    if l_r + 1 <= t <= e_r:
                        deliveries.append(self.y_deliv[r, t])
                
                if deliveries:
                    self.model.addConstr(
                        gp.quicksum(deliveries) <= cap_j,
                        name=f"foodbank_cap_{j}_{t}"
                    )
        
        # Transportation capacity
        for t in self.T:
            cap_trans = self.transport_capacity[t]
            fleet_usage = []
            
            for r in self.R_direct:
                req = self._get_requirement_by_id(r)
                l_r = req['release_date']
                e_r = req['expiration_date']
                if l_r <= t <= e_r:
                    fleet_usage.append(self.y_deliv[r, t])
            
            for r in self.R_indirect:
                req = self._get_requirement_by_id(r)
                l_r = req['release_date']
                e_r = req['expiration_date']
                if l_r <= t < e_r:
                    fleet_usage.append(self.y_pickup[r, t])
            
            for r in self.R_indirect:
                req = self._get_requirement_by_id(r)
                l_r = req['release_date']
                e_r = req['expiration_date']
                if l_r + 1 <= t <= e_r:
                    fleet_usage.append(self.y_deliv[r, t])
            
            if fleet_usage:
                self.model.addConstr(
                    gp.quicksum(fleet_usage) <= cap_trans,
                    name=f"transport_cap_{t}"
                )
        
        # Synchronization for INDIRECT requirements
        for r in self.R_indirect:
            req = self._get_requirement_by_id(r)
            l_r = req['release_date']
            e_r = req['expiration_date']
            
            for t in range(l_r, e_r):
                self.model.addConstr(
                    self.y_pickup[r, t] == self.y_deliv[r, t + 1],
                    name=f"sync_{r}_{t}"
                )
    
    def optimize(self):
        """Solve the optimization model."""
        self.model.optimize()
        return self.model.Status
    
    def get_results(self):
        """
        Extract results from the solved model.
        
        Returns:
            dict: Dictionary with objective value and total waste
        """
        if self.model.Status not in [GRB.OPTIMAL, GRB.TIME_LIMIT]:
            return None
        
        if self.model.SolCount == 0:
            return None
        
        total_waste = sum(self.w[r].X for r in self.R_direct + self.R_indirect)
        
        return {
            'objective_value': self.model.ObjVal,
            'total_waste': total_waste,
            'status': self.model.Status
        }


class FactorialExperiment:
    """
    Clase para ejecutar y analizar un diseño factorial completo 2².
    """
    
    def __init__(self, instance_file, output_dir='resultados_experimento'):
        """
        Inicializar el experimento factorial.
        
        Args:
            instance_file: Ruta al archivo JSON con los datos de la instancia
            output_dir: Directorio para guardar los resultados
        """
        self.instance_file = instance_file
        self.output_dir = output_dir
        self.results = []
        self.results_df = None

        # Crear directorio de salida si no existe
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # Cargar datos del archivo para obtener valores base de c_trans y pi
        with open(instance_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        params = data.get('parameters', {})
        self.base_c_trans = params.get('c_trans', 0.0)
        self.base_pi = params.get('pi_penalty', 0.0)
    
    def define_factor_levels(self):
        """
    Definir los niveles de los factores del experimento.
    Factor A: Costo de transporte (ctrans)
    Factor B: Penalidad por destrucción (pi)
    """
        # Usar los valores base cargados desde el archivo
        factor_levels = {
            'c_trans': {
                'Bajo': self.base_c_trans * 0.10,   # 10% del valor base
                'Alto': self.base_c_trans * 3.0     # 300% del valor base
            },
            'pi_penalty': {
                'Bajo': self.base_pi * 0.10,
                'Alto': self.base_pi * 3.0
            }
        }
        return factor_levels
    
    def run_experiment(self, replications=1, time_limit=300):
        """
        Ejecutar el diseño factorial completo 2².
        
        Args:
            replications: Número de réplicas por tratamiento
            time_limit: Límite de tiempo por corrida (segundos)
        """
        print("=" * 80)
        print("EXPERIMENTO 1: DISEÑO FACTORIAL COMPLETO 2²")
        print("Sensibilidad del Beneficio ante Costos Operativos y Penalizaciones")
        print("=" * 80)
        
        factor_levels = self.define_factor_levels()
        
        # Generar todas las combinaciones de factores (2² = 4 tratamientos)
        c_trans_levels = list(factor_levels['c_trans'].items())
        pi_levels = list(factor_levels['pi_penalty'].items())
        
        treatments = list(product(c_trans_levels, pi_levels))
        
        print(f"\nNúmero de tratamientos: {len(treatments)}")
        print(f"Réplicas por tratamiento: {replications}")
        print(f"Total de corridas: {len(treatments) * replications}")
        print(f"Límite de tiempo por corrida: {time_limit}s")
        
        # Ejecutar cada tratamiento
        run_number = 1
        total_runs = len(treatments) * replications
        
        for (c_trans_label, c_trans_value), (pi_label, pi_value) in treatments:
            print(f"\n{'='*80}")
            print(f"TRATAMIENTO: ctrans={c_trans_label}, pi={pi_label}")
            print(f"  c_trans = {c_trans_value} $/kg-km")
            print(f"  pi = {pi_value} $")
            print(f"{'='*80}")
            
            for rep in range(1, replications + 1):
                print(f"\nCorrida {run_number}/{total_runs} (Réplica {rep}/{replications})")
                
                start_time = time.time()
                
                # Crear ambiente de Gurobi
                with gp.Env(empty=True) as env:
                    env.setParam('OutputFlag', 0)  # Silenciar salida del solver
                    env.setParam('TimeLimit', time_limit)
                    env.start()
                    
                    # Crear y configurar el optimizador
                    with FoodDonationOptimizer(env) as optimizer:
                        try:
                            # Cargar datos
                            optimizer.load_data_from_json(self.instance_file)
                            
                            # Modificar parámetros según el tratamiento
                            optimizer.c_trans = c_trans_value
                            optimizer.pi = pi_value
                            
                            # Construir y resolver modelo
                            optimizer.build_model()
                            status = optimizer.optimize()
                            
                            # Extraer resultados
                            results = optimizer.get_results()
                            
                            elapsed_time = time.time() - start_time
                            
                            if results is not None:
                                # Almacenar resultados
                                result_record = {
                                    'run': run_number,
                                    'replication': rep,
                                    'c_trans_level': c_trans_label,
                                    'c_trans_value': c_trans_value,
                                    'pi_level': pi_label,
                                    'pi_value': pi_value,
                                    'treatment': f"{c_trans_label}_{pi_label}",
                                    'Y1_benefit': results['objective_value'],
                                    'Y2_waste': results['total_waste'],
                                    'solve_time': elapsed_time,
                                    'status': 'Optimal' if status == GRB.OPTIMAL else 'Time_Limit'
                                }
                                
                                self.results.append(result_record)
                                
                                print(f"  ✓ Beneficio Neto (Y1): ${results['objective_value']:,.2f}")
                                print(f"  ✓ Desperdicio Total (Y2): {results['total_waste']:,.2f} kg")
                                print(f"  ✓ Tiempo de solución: {elapsed_time:.2f}s")
                            else:
                                print(f"  ✗ No se encontró solución factible")
                                
                        except Exception as e:
                            print(f"  ✗ Error: {e}")
                
                run_number += 1
        
        # Convertir resultados a DataFrame
        self.results_df = pd.DataFrame(self.results)
        
        print(f"\n{'='*80}")
        print("EXPERIMENTO COMPLETADO")
        print(f"{'='*80}")
        print(f"Total de corridas exitosas: {len(self.results)}/{total_runs}")
    
    def analyze_results(self):
        """
        Analizar los resultados del experimento factorial.
        Calcular efectos principales e interacciones.
        """
        if self.results_df is None or len(self.results_df) == 0:
            print("No hay resultados para analizar")
            return
        
        print(f"\n{'='*80}")
        print("ANÁLISIS DE RESULTADOS")
        print(f"{'='*80}")
        
        # Estadísticas descriptivas por tratamiento
        print("\n1. ESTADÍSTICAS DESCRIPTIVAS POR TRATAMIENTO")
        print("-" * 80)
        
        grouped = self.results_df.groupby(['c_trans_level', 'pi_level']).agg({
            'Y1_benefit': ['mean', 'std', 'min', 'max'],
            'Y2_waste': ['mean', 'std', 'min', 'max']
        }).round(2)
        
        print(grouped)
        
        # Calcular efectos principales e interacciones usando codificación -1, +1
        print("\n2. EFECTOS PRINCIPALES E INTERACCIONES")
        print("-" * 80)
        
        # Codificar factores: Bajo = -1, Alto = +1
        df_coded = self.results_df.copy()
        df_coded['A'] = df_coded['c_trans_level'].map({'Bajo': -1, 'Alto': 1})
        df_coded['B'] = df_coded['pi_level'].map({'Bajo': -1, 'Alto': 1})
        df_coded['AB'] = df_coded['A'] * df_coded['B']
        
        # Promedios por nivel de factor
        mean_Y1_low_A = df_coded[df_coded['A'] == -1]['Y1_benefit'].mean()
        mean_Y1_high_A = df_coded[df_coded['A'] == 1]['Y1_benefit'].mean()
        mean_Y1_low_B = df_coded[df_coded['B'] == -1]['Y1_benefit'].mean()
        mean_Y1_high_B = df_coded[df_coded['B'] == 1]['Y1_benefit'].mean()
        
        mean_Y2_low_A = df_coded[df_coded['A'] == -1]['Y2_waste'].mean()
        mean_Y2_high_A = df_coded[df_coded['A'] == 1]['Y2_waste'].mean()
        mean_Y2_low_B = df_coded[df_coded['B'] == -1]['Y2_waste'].mean()
        mean_Y2_high_B = df_coded[df_coded['B'] == 1]['Y2_waste'].mean()
        
        # Calcular efectos principales
        effect_A_Y1 = mean_Y1_high_A - mean_Y1_low_A
        effect_B_Y1 = mean_Y1_high_B - mean_Y1_low_B
        
        effect_A_Y2 = mean_Y2_high_A - mean_Y2_low_A
        effect_B_Y2 = mean_Y2_high_B - mean_Y2_low_B
        
        # Calcular interacción AB
        mean_both_high = df_coded[(df_coded['A'] == 1) & (df_coded['B'] == 1)]['Y1_benefit'].mean()
        mean_both_low = df_coded[(df_coded['A'] == -1) & (df_coded['B'] == -1)]['Y1_benefit'].mean()
        mean_A_high_B_low = df_coded[(df_coded['A'] == 1) & (df_coded['B'] == -1)]['Y1_benefit'].mean()
        mean_A_low_B_high = df_coded[(df_coded['A'] == -1) & (df_coded['B'] == 1)]['Y1_benefit'].mean()
        
        interaction_AB_Y1 = ((mean_both_high + mean_both_low) - (mean_A_high_B_low + mean_A_low_B_high)) / 2
        
        mean_both_high_Y2 = df_coded[(df_coded['A'] == 1) & (df_coded['B'] == 1)]['Y2_waste'].mean()
        mean_both_low_Y2 = df_coded[(df_coded['A'] == -1) & (df_coded['B'] == -1)]['Y2_waste'].mean()
        mean_A_high_B_low_Y2 = df_coded[(df_coded['A'] == 1) & (df_coded['B'] == -1)]['Y2_waste'].mean()
        mean_A_low_B_high_Y2 = df_coded[(df_coded['A'] == -1) & (df_coded['B'] == 1)]['Y2_waste'].mean()
        
        interaction_AB_Y2 = ((mean_both_high_Y2 + mean_both_low_Y2) - (mean_A_high_B_low_Y2 + mean_A_low_B_high_Y2)) / 2
        
        print("\nEfectos sobre Y1 (Beneficio Neto):")
        print(f"  Efecto Principal A (costo transporte): {effect_A_Y1:,.2f}")
        print(f"  Efecto Principal B (penalidad): {effect_B_Y1:,.2f}")
        print(f"  Efecto Interacción AB: {interaction_AB_Y1:,.2f}")
        
        print("\nEfectos sobre Y2 (Desperdicio Total):")
        print(f"  Efecto Principal A (costo transporte): {effect_A_Y2:,.2f} kg")
        print(f"  Efecto Principal B (penalidad): {effect_B_Y2:,.2f} kg")
        print(f"  Efecto Interacción AB: {interaction_AB_Y2:,.2f} kg")
        
        # Interpretación
        print("\n3. INTERPRETACIÓN DE RESULTADOS")
        print("-" * 80)
        
        print("\nBeneficio Neto (Y1):")
        if effect_A_Y1 < 0:
            print(f"  • Aumentar el costo de transporte REDUCE el beneficio en ${abs(effect_A_Y1):,.2f}")
        else:
            print(f"  • Aumentar el costo de transporte AUMENTA el beneficio en ${effect_A_Y1:,.2f}")
        
        if effect_B_Y1 < 0:
            print(f"  • Aumentar la penalidad REDUCE el beneficio en ${abs(effect_B_Y1):,.2f}")
        else:
            print(f"  • Aumentar la penalidad AUMENTA el beneficio en ${effect_B_Y1:,.2f}")
        
        if abs(interaction_AB_Y1) > 0.1 * max(abs(effect_A_Y1), abs(effect_B_Y1)):
            print(f"  • Existe INTERACCIÓN significativa (AB = ${interaction_AB_Y1:,.2f})")
            print("    El efecto de un factor depende del nivel del otro factor")
        else:
            print("  • No hay interacción significativa entre los factores")
        
        print("\nDesperdicio Total (Y2):")
        if effect_A_Y2 < 0:
            print(f"  • Aumentar el costo de transporte REDUCE el desperdicio en {abs(effect_A_Y2):,.2f} kg")
        else:
            print(f"  • Aumentar el costo de transporte AUMENTA el desperdicio en {effect_A_Y2:,.2f} kg")
        
        if effect_B_Y2 < 0:
            print(f"  • Aumentar la penalidad REDUCE el desperdicio en {abs(effect_B_Y2):,.2f} kg")
        else:
            print(f"  • Aumentar la penalidad AUMENTA el desperdicio en {effect_B_Y2:,.2f} kg")
        
        # Análisis de sustitución
        print("\n4. ANÁLISIS DE EFECTO DE SUSTITUCIÓN")
        print("-" * 80)
        
        # Comparar escenarios extremos
        scenario_low_trans_low_penalty = df_coded[(df_coded['A'] == -1) & (df_coded['B'] == -1)]['Y1_benefit'].mean()
        scenario_high_trans_low_penalty = df_coded[(df_coded['A'] == 1) & (df_coded['B'] == -1)]['Y1_benefit'].mean()
        scenario_low_trans_high_penalty = df_coded[(df_coded['A'] == -1) & (df_coded['B'] == 1)]['Y1_benefit'].mean()
        scenario_high_trans_high_penalty = df_coded[(df_coded['A'] == 1) & (df_coded['B'] == 1)]['Y1_benefit'].mean()
        
        print(f"\nBeneficio Neto por Escenario:")
        print(f"  • Bajo costo transporte + Baja penalidad: ${scenario_low_trans_low_penalty:,.2f}")
        print(f"  • Alto costo transporte + Baja penalidad: ${scenario_high_trans_low_penalty:,.2f}")
        print(f"  • Bajo costo transporte + Alta penalidad: ${scenario_low_trans_high_penalty:,.2f}")
        print(f"  • Alto costo transporte + Alta penalidad: ${scenario_high_trans_high_penalty:,.2f}")
        
        # Evaluar si existe efecto de sustitución
        trade_off_1 = scenario_high_trans_low_penalty - scenario_low_trans_high_penalty
        
        print("\n¿Existe efecto de sustitución?")
        if trade_off_1 > 0:
            print(f"  • SÍ: Pagar alto costo de transporte con baja penalidad es MEJOR")
            print(f"    que bajo costo de transporte con alta penalidad")
            print(f"    Diferencia: ${trade_off_1:,.2f}")
        else:
            print(f"  • NO: Bajo costo de transporte con alta penalidad es MEJOR")
            print(f"    que alto costo de transporte con baja penalidad")
            print(f"    Diferencia: ${abs(trade_off_1):,.2f}")
        
        # Guardar análisis en archivo
        analysis_file = f"{self.output_dir}/analisis_efectos.txt"
        with open(analysis_file, 'w', encoding='utf-8') as f:
            f.write("ANÁLISIS DE EFECTOS - DISEÑO FACTORIAL 2²\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"Efecto Principal A (costo transporte) sobre Y1: {effect_A_Y1:,.2f}\n")
            f.write(f"Efecto Principal B (penalidad) sobre Y1: {effect_B_Y1:,.2f}\n")
            f.write(f"Efecto Interacción AB sobre Y1: {interaction_AB_Y1:,.2f}\n\n")
            f.write(f"Efecto Principal A (costo transporte) sobre Y2: {effect_A_Y2:,.2f} kg\n")
            f.write(f"Efecto Principal B (penalidad) sobre Y2: {effect_B_Y2:,.2f} kg\n")
            f.write(f"Efecto Interacción AB sobre Y2: {interaction_AB_Y2:,.2f} kg\n")
        
        print(f"\n✓ Análisis guardado en: {analysis_file}")
    
    def export_results(self):
        """
        Exportar resultados a archivos CSV y JSON.
        """
        if self.results_df is None or len(self.results_df) == 0:
            print("No hay resultados para exportar")
            return
        
        print(f"\n{'='*80}")
        print("EXPORTANDO RESULTADOS")
        print(f"{'='*80}")
        
        # Exportar a CSV
        csv_file = f"{self.output_dir}/resultados_experimento.csv"
        self.results_df.to_csv(csv_file, index=False, encoding='utf-8')
        print(f"✓ Resultados exportados a CSV: {csv_file}")
        
        # Exportar a JSON
        json_file = f"{self.output_dir}/resultados_experimento.json"
        self.results_df.to_json(json_file, orient='records', indent=2)
        print(f"✓ Resultados exportados a JSON: {json_file}")
        
        # Exportar resumen estadístico
        summary = self.results_df.groupby(['c_trans_level', 'pi_level']).agg({
            'Y1_benefit': ['mean', 'std', 'min', 'max', 'count'],
            'Y2_waste': ['mean', 'std', 'min', 'max']
        }).round(2)
        
        summary_file = f"{self.output_dir}/resumen_estadistico.csv"
        summary.to_csv(summary_file, encoding='utf-8')
        print(f"✓ Resumen estadístico exportado: {summary_file}")
    
    def generate_report(self):
        """
        Generar un reporte completo del experimento en formato Markdown.
        """
        if self.results_df is None or len(self.results_df) == 0:
            print("No hay resultados para generar reporte")
            return
        
        print(f"\n{'='*80}")
        print("GENERANDO REPORTE")
        print(f"{'='*80}")
        
        report_file = f"{self.output_dir}/reporte_experimento.md"
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("# EXPERIMENTO 1: Diseño Factorial Completo 2²\n\n")
            f.write("## Sensibilidad del Beneficio ante Costos Operativos y Penalizaciones\n\n")
            
            f.write("### 1. Objetivo del Experimento\n\n")
            f.write("Determinar cómo el costo de transporte y la penalidad por desperdicio ")
            f.write("afectan la rentabilidad del sistema, identificando si existe un \"efecto de sustitución\" ")
            f.write("donde es preferible pagar un alto costo del transporte que incurrir en ")
            f.write("penalidades por destrucción.\n\n")
            
            f.write("### 2. Pregunta de Investigación\n\n")
            f.write("¿En qué medida la interacción entre el costo de transporte propio y la ")
            f.write("penalidad por desperdicio de alimento condiciona la rentabilidad del sistema ")
            f.write("de donaciones? ¿Existe un umbral de costo donde la destrucción de alimentos ")
            f.write("resulta económicamente superior al transporte?\n\n")
            
            f.write("### 3. Diseño Experimental\n\n")
            f.write("**Tipo de Diseño:** Factorial Completo 2²\n\n")
            
            f.write("**Factores y Niveles:**\n\n")
            factor_levels = self.define_factor_levels()
            f.write(f"- **Factor A (Costo de transporte):**\n")
            f.write(f"  - Bajo: {factor_levels['c_trans']['Bajo']} $/kg-km\n")
            f.write(f"  - Alto: {factor_levels['c_trans']['Alto']} $/kg-km\n\n")
            f.write(f"- **Factor B (Penalidad por destrucción):**\n")
            f.write(f"  - Bajo: {factor_levels['pi_penalty']['Bajo']} $ (costo marginal)\n")
            f.write(f"  - Alto: {factor_levels['pi_penalty']['Alto']} $ (costo punitivo)\n\n")
            
            f.write("**Variables de Respuesta:**\n\n")
            f.write("- **Y1:** Beneficio Neto Total (Función Objetivo Z)\n")
            f.write("- **Y2:** Cantidad total de alimento destruido (kg)\n\n")
            
            f.write("**Escenario:**\n\n")
            f.write("- Operación de 30 días\n")
            f.write("- Demanda constante de requerimientos directos e indirectos\n")
            f.write("- Incentivos fiscales en nivel medio (β = 0.35)\n")
            f.write("- Capacidades de Bancos de Alimentos al 100%\n")
            f.write("- Orígenes distribuidos equitativamente entre fábricas (M) y clientes (C)\n\n")
            
            f.write("### 4. Resultados\n\n")
            
            # Tabla de resultados promedio
            grouped = self.results_df.groupby(['c_trans_level', 'pi_level']).agg({
                'Y1_benefit': ['mean', 'std'],
                'Y2_waste': ['mean', 'std']
            }).round(2)
            
            f.write("#### Tabla 1: Resultados Promedio por Tratamiento\n\n")
            f.write("| Costo Trans. | Penalidad | Beneficio Neto (Y1) | Desv. Std. | Desperdicio (Y2) | Desv. Std. |\n")
            f.write("|--------------|-----------|---------------------|------------|------------------|------------|\n")
            
            for idx, row in grouped.iterrows():
                c_trans_level, pi_level = idx
                f.write(f"| {c_trans_level:12} | {pi_level:9} | ")
                f.write(f"${row[('Y1_benefit', 'mean')]:>17,.2f} | ")
                f.write(f"${row[('Y1_benefit', 'std')]:>9,.2f} | ")
                f.write(f"{row[('Y2_waste', 'mean')]:>15,.2f} | ")
                f.write(f"{row[('Y2_waste', 'std')]:>9,.2f} |\n")
            
            f.write("\n")
            
            # Calcular efectos
            df_coded = self.results_df.copy()
            df_coded['A'] = df_coded['c_trans_level'].map({'Bajo': -1, 'Alto': 1})
            df_coded['B'] = df_coded['pi_level'].map({'Bajo': -1, 'Alto': 1})
            
            mean_Y1_low_A = df_coded[df_coded['A'] == -1]['Y1_benefit'].mean()
            mean_Y1_high_A = df_coded[df_coded['A'] == 1]['Y1_benefit'].mean()
            mean_Y1_low_B = df_coded[df_coded['B'] == -1]['Y1_benefit'].mean()
            mean_Y1_high_B = df_coded[df_coded['B'] == 1]['Y1_benefit'].mean()
            
            effect_A_Y1 = mean_Y1_high_A - mean_Y1_low_A
            effect_B_Y1 = mean_Y1_high_B - mean_Y1_low_B
            
            mean_Y2_low_A = df_coded[df_coded['A'] == -1]['Y2_waste'].mean()
            mean_Y2_high_A = df_coded[df_coded['A'] == 1]['Y2_waste'].mean()
            mean_Y2_low_B = df_coded[df_coded['B'] == -1]['Y2_waste'].mean()
            mean_Y2_high_B = df_coded[df_coded['B'] == 1]['Y2_waste'].mean()
            
            effect_A_Y2 = mean_Y2_high_A - mean_Y2_low_A
            effect_B_Y2 = mean_Y2_high_B - mean_Y2_low_B
            
            f.write("#### Tabla 2: Efectos Principales\n\n")
            f.write("| Factor | Efecto sobre Y1 (Beneficio) | Efecto sobre Y2 (Desperdicio) |\n")
            f.write("|--------|------------------------------|-------------------------------|\n")
            f.write(f"| Factor A (Costo Trans.) | ${effect_A_Y1:>25,.2f} | {effect_A_Y2:>28,.2f} kg |\n")
            f.write(f"| Factor B (Penalidad)    | ${effect_B_Y1:>25,.2f} | {effect_B_Y2:>28,.2f} kg |\n")
            
            f.write("\n")
            
            f.write("### 5. Conclusiones\n\n")
            
            if effect_A_Y1 < 0:
                f.write(f"1. **Efecto del costo de transporte:** Aumentar el costo de transporte ")
                f.write(f"reduce el beneficio neto en **${abs(effect_A_Y1):,.2f}**. ")
                f.write("Esto indica que costos de transporte más altos disminuyen la rentabilidad del sistema.\n\n")
            
            if effect_B_Y1 < 0:
                f.write(f"2. **Efecto de la penalidad:** Aumentar la penalidad por desperdicio ")
                f.write(f"reduce el beneficio neto en **${abs(effect_B_Y1):,.2f}**. ")
                f.write("Sin embargo, esto incentiva una mejor gestión del desperdicio.\n\n")
            
            if effect_B_Y2 < 0:
                f.write(f"3. **Impacto en desperdicio:** Una penalidad más alta reduce el desperdicio en ")
                f.write(f"**{abs(effect_B_Y2):,.2f} kg**, demostrando que las penalizaciones son efectivas ")
                f.write("para minimizar el desperdicio de alimentos.\n\n")
            
            f.write("### 6. Recomendaciones\n\n")
            f.write("- Se recomienda buscar un equilibrio entre costos de transporte y penalizaciones\n")
            f.write("- Considerar inversiones en logística para reducir costos de transporte\n")
            f.write("- Implementar sistemas de monitoreo para minimizar desperdicio\n\n")
            
            f.write("---\n\n")
            f.write(f"*Reporte generado automáticamente el {time.strftime('%Y-%m-%d %H:%M:%S')}*\n")
        
        print(f"✓ Reporte generado en: {report_file}")


def main():
    """
    Función principal para ejecutar el experimento factorial.
    """
    print("=" * 80)
    print("SISTEMA DE EXPERIMENTACIÓN - DISEÑO FACTORIAL 2²")
    print("Optimización de Donaciones de Alimentos")
    print("=" * 80)
    
    # Configuración del experimento
    instance_file = os.path.join(INSTANCE_DIR, 'instance_distance_exp.json')
    output_dir = "resultados_experimento"
    
    # Crear experimento
    experiment = FactorialExperiment(instance_file, output_dir)
    
    try:
        # Ejecutar experimento
        # Para pruebas rápidas: replications=1, time_limit=60
        # Para resultados robustos: replications=3, time_limit=300
        experiment.run_experiment(replications=1, time_limit=60)
        
        # Analizar resultados
        experiment.analyze_results()
        
        # Exportar resultados
        experiment.export_results()
        
        # Generar reporte
        experiment.generate_report()
        
        print(f"\n{'='*80}")
        print("EXPERIMENTO COMPLETADO EXITOSAMENTE")
        print(f"{'='*80}")
        print(f"\nTodos los resultados se encuentran en el directorio: {output_dir}/")
        print("\nArchivos generados:")
        print(f"  • resultados_experimento.csv - Datos completos")
        print(f"  • resultados_experimento.json - Datos en formato JSON")
        print(f"  • resumen_estadistico.csv - Resumen por tratamiento")
        print(f"  • analisis_efectos.txt - Análisis de efectos principales")
        print(f"  • reporte_experimento.md - Reporte completo en Markdown")
        
    except FileNotFoundError:
        print(f"\n❌ Error: No se encontró el archivo '{instance_file}'")
        print("Por favor, asegúrate de que el archivo de instancia existe en el directorio actual.")
    except Exception as e:
        print(f"\n❌ Error durante la ejecución del experimento: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
