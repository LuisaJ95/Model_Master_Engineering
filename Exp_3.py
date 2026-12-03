"""
EXPERIMENTO FACTORIAL 3² - INTERACCIÓN ENTRE INCENTIVOS FISCALES Y CAPACIDAD DE TRANSPORTE

Este experimento analiza el efecto conjunto de:
- Factor 1: Beneficio fiscal (β) - 3 niveles (Bajo 0.10×base, Medio base, Alto 0.95; siempre β < 1)
- Factor 2: Capacidad de transporte propia - 3 niveles

Total: 9 escenarios experimentales (3×3)

Variables de respuesta:
1. Beneficio neto total
2. Tasa de cumplimiento
3. Porcentaje de subcontratación

Análisis:
- Gráficos de interacción
- Eta cuadrado (η²) para cuantificar tamaño del efecto
- Matriz de elasticidad
"""

import gurobipy as gp
from gurobipy import GRB
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from copy import deepcopy
import time
import os

# Instance JSON files live in the Instances/ folder next to this script
INSTANCE_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd(),
    'Instances')

# Tasa de cambio para figuras en USD
COP_PER_USD = 4052.86


# ==============================================================================
# CLASE OPTIMIZADOR (COPIADA DEL MODELO ORIGINAL)
# ==============================================================================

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
            else:  # Client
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
        """Helper function to get requirement data by ID (O(1) lookup)."""
        return self.requirements_dict.get(req_id)
    
    def build_model(self):
        """Build the optimization model."""
        # Create model
        self.model = gp.Model("FoodDonationOptimization", env=self.env)
        
        # Create variables
        self._create_variables()
        
        # Set objective
        self._set_objective()
        
        # Add constraints
        self._add_constraints()
        
        # Update model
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
                    lb=0, vtype=GRB.CONTINUOUS,
                    name=f"y_deliv_D_{r}_{t}"
                )
                
                self.x_out[r, t] = self.model.addVar(
                    lb=0, vtype=GRB.CONTINUOUS,
                    name=f"x_out_{r}_{t}"
                )
        
        # Variables for INDIRECT requirements
        for r in self.R_indirect:
            req = self._get_requirement_by_id(r)
            l_r = req['release_date']
            e_r = req['expiration_date']
            
            for t in range(l_r, e_r):
                self.y_pickup[r, t] = self.model.addVar(
                    lb=0, vtype=GRB.CONTINUOUS,
                    name=f"y_pickup_{r}_{t}"
                )
            
            for t in range(l_r + 1, e_r + 1):
                self.y_deliv[r, t] = self.model.addVar(
                    lb=0, vtype=GRB.CONTINUOUS,
                    name=f"y_deliv_I_{r}_{t}"
                )
        
        # Waste variables
        for r in self.R_direct + self.R_indirect:
            self.w[r] = self.model.addVar(
                lb=0, vtype=GRB.CONTINUOUS,
                name=f"w_{r}"
            )
    
    def _set_objective(self):
        """Set the objective function to maximize net benefit."""
        product_benefit_terms = []
        
        # Direct requirements
        for r in self.R_direct:
            req = self._get_requirement_by_id(r)
            product = req['product']
            c_prod = self.product_costs.get(product, 0)
            l_r = req['release_date']
            e_r = req['expiration_date']
            
            benefit_coef = self.beta * c_prod
            
            for t in range(l_r, e_r + 1):
                product_benefit_terms.append(benefit_coef * self.y_deliv[r, t])
                product_benefit_terms.append(benefit_coef * self.x_out[r, t])
        
        # Indirect requirements
        for r in self.R_indirect:
            req = self._get_requirement_by_id(r)
            product = req['product']
            c_prod = self.product_costs.get(product, 0)
            l_r = req['release_date']
            e_r = req['expiration_date']
            
            benefit_coef = self.beta * c_prod
            
            for t in range(l_r + 1, e_r + 1):
                product_benefit_terms.append(benefit_coef * self.y_deliv[r, t])
        
        # Transportation benefit terms
        transport_benefit_terms = []
        
        # Direct requirements
        for r in self.R_direct:
            req = self._get_requirement_by_id(r)
            dist = req['distance']
            l_r = req['release_date']
            e_r = req['expiration_date']
            
            benefit_coef = self.beta * self.c_trans * dist
            
            for t in range(l_r, e_r + 1):
                transport_benefit_terms.append(benefit_coef * self.y_deliv[r, t])
                transport_benefit_terms.append(benefit_coef * self.alpha * self.x_out[r, t])
        
        # Indirect requirements
        for r in self.R_indirect:
            req = self._get_requirement_by_id(r)
            dist_indir = req['dist_indirect']
            l_r = req['release_date']
            e_r = req['expiration_date']
            
            benefit_coef = self.beta * self.c_trans * dist_indir
            
            for t in range(l_r + 1, e_r + 1):
                transport_benefit_terms.append(benefit_coef * self.y_deliv[r, t])
        
        # Transportation cost terms
        transport_cost_terms = []
        
        # Direct requirements
        for r in self.R_direct:
            req = self._get_requirement_by_id(r)
            dist = req['distance']
            l_r = req['release_date']
            e_r = req['expiration_date']
            
            cost_coef = self.c_trans * dist
            
            for t in range(l_r, e_r + 1):
                transport_cost_terms.append(cost_coef * self.y_deliv[r, t])
        
        # Indirect requirements
        for r in self.R_indirect:
            req = self._get_requirement_by_id(r)
            dist_indir = req['dist_indirect']
            l_r = req['release_date']
            e_r = req['expiration_date']
            
            cost_coef = self.c_trans * dist_indir
            
            for t in range(l_r + 1, e_r + 1):
                transport_cost_terms.append(cost_coef * self.y_deliv[r, t])
        
        # Outsourcing cost terms
        outsource_cost_terms = []
        
        for r in self.R_direct:
            req = self._get_requirement_by_id(r)
            dist = req['distance']
            l_r = req['release_date']
            e_r = req['expiration_date']
            
            cost_coef = self.alpha * self.c_trans * dist
            
            for t in range(l_r, e_r + 1):
                outsource_cost_terms.append(cost_coef * self.x_out[r, t])
        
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
                gp.quicksum(
                    self.y_deliv[r, t] + self.x_out[r, t]
                    for t in range(l_r, e_r + 1)
                ) + self.w[r] == q_r,
                name=f"flow_direct_{r}"
            )
        
        # Flow conservation for INDIRECT requirements
        for r in self.R_indirect:
            req = self._get_requirement_by_id(r)
            q_r = req['quantity']
            l_r = req['release_date']
            e_r = req['expiration_date']
            
            self.model.addConstr(
                gp.quicksum(
                    self.y_deliv[r, t]
                    for t in range(l_r + 1, e_r + 1)
                ) + self.w[r] == q_r,
                name=f"flow_indirect_{r}"
            )
        
        # Food bank capacity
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
    
    def get_metrics(self):
        """Calculate and return key metrics."""
        if self.model.Status not in [GRB.OPTIMAL, GRB.TIME_LIMIT]:
            return None
        
        if self.model.SolCount == 0:
            return None
        
        metrics = {
            'objetivo': self.model.ObjVal,
            'total_disponible': 0,
            'total_donado': 0,
            'total_desperdiciado': 0,
            'total_subcontratado': 0,
            'tasa_cumplimiento': 0,
            'pct_subcontratacion': 0
        }
        
        # Calculate totals
        for r in self.R_direct + self.R_indirect:
            req = self._get_requirement_by_id(r)
            metrics['total_disponible'] += req['quantity']
            metrics['total_desperdiciado'] += self.w[r].X
        
        # Direct deliveries
        for r in self.R_direct:
            req = self._get_requirement_by_id(r)
            l_r = req['release_date']
            e_r = req['expiration_date']
            
            for t in range(l_r, e_r + 1):
                metrics['total_donado'] += self.y_deliv[r, t].X
                metrics['total_donado'] += self.x_out[r, t].X
                metrics['total_subcontratado'] += self.x_out[r, t].X
        
        # Indirect deliveries
        for r in self.R_indirect:
            req = self._get_requirement_by_id(r)
            l_r = req['release_date']
            e_r = req['expiration_date']
            
            for t in range(l_r + 1, e_r + 1):
                metrics['total_donado'] += self.y_deliv[r, t].X
        
        # Calculate rates
        if metrics['total_disponible'] > 0:
            metrics['tasa_cumplimiento'] = (metrics['total_donado'] / metrics['total_disponible']) * 100
        
        if metrics['total_donado'] > 0:
            metrics['pct_subcontratacion'] = (metrics['total_subcontratado'] / metrics['total_donado']) * 100
        
        return metrics


# ==============================================================================
# DISEÑO EXPERIMENTAL FACTORIAL 3²
# ==============================================================================

class ExperimentoFactorial:
    """
    Experimento factorial 3² para analizar la interacción entre:
    - Beneficio fiscal (β)
    - Capacidad de transporte propia
    """
    
    def __init__(self, instance_file='instance_distance_exp.json'):
        """
        Inicializar experimento.
        
        Args:
            instance_file: Archivo JSON con los datos de la instancia
        """
        self.instance_file = instance_file
        self.resultados = []
        
        # Cargar datos base
        with open(instance_file, 'r', encoding='utf-8') as f:
            self.data_base = json.load(f)
        
        # Guardar valores base originales
        self.beta_base = self.data_base['parameters']['beta_1']
        self.capacidad_base = self.data_base['parameters']['transport_capacity_per_period']
        
        print("="*80)
        print("EXPERIMENTO FACTORIAL 3² - INTERACCIÓN β × CAPACIDAD DE TRANSPORTE")
        print("="*80)
        print(f"\nValores base:")
        print(f"  β (beneficio fiscal): {self.beta_base}")
        print(f"  Capacidad transporte: {self.capacidad_base} kg/periodo")
    
    def definir_niveles_factoriales(self):
        """
        Define los 3 niveles para cada factor.
        
        Factor 1 (β): Bajo (10% del base), Medio (base), Alto (0.95, valor absoluto)
        Factor 2 (Capacidad): Limitada (10%), Estándar (100%), Expandida (400%)

        V2: el nivel Alto de β era 4 × base (= 1.48 con base 0.37). Con β ≥ 1 el
        efecto neto del transporte, (β − 1)·c_trans, es positivo y el modelo
        terceriza por ganancia fiscal, no por necesidad operativa. Se fija en
        0.95, el mismo valor alto usado en la validación (model_validation.py).
        """
        # Niveles del factor 1: Beneficio fiscal (β)
        self.niveles_beta = {
            'Bajo': 0.10 * self.beta_base,
            'Medio': 1.00 * self.beta_base,
            'Alto': 0.95
        }

        # β debe estar en [0, 1): ningún régimen fiscal devuelve más del 100 % del costo
        for nivel, valor in self.niveles_beta.items():
            if not 0 <= valor < 1:
                raise ValueError(
                    f"Nivel de β '{nivel}' = {valor:.4f} fuera de [0, 1). "
                    "Con β ≥ 1 el transporte genera ganancia por sí mismo."
                )
        
        # Niveles del factor 2: Capacidad de transporte
        self.niveles_capacidad = {
            'Limitada': 0.10 * self.capacidad_base,
            'Estándar': 1.00 * self.capacidad_base,
            'Expandida': 4.00 * self.capacidad_base
        }
        
        print("\n" + "-"*80)
        print("NIVELES FACTORIALES DEFINIDOS")
        print("-"*80)
        
        print("\nFactor 1 - Beneficio Fiscal (β):")
        for nivel, valor in self.niveles_beta.items():
            pct = (valor / self.beta_base) * 100
            print(f"  {nivel:10s}: {valor:.4f} ({pct:.0f}% del base)")
        
        print("\nFactor 2 - Capacidad de Transporte:")
        for nivel, valor in self.niveles_capacidad.items():
            pct = (valor / self.capacidad_base) * 100
            print(f"  {nivel:10s}: {valor:.2f} kg ({pct:.0f}% del base)")
    
    def generar_escenarios(self):
        """
        Genera las 9 combinaciones factoriales (3×3).
        """
        self.escenarios = []
        
        for nombre_beta, valor_beta in self.niveles_beta.items():
            for nombre_cap, valor_cap in self.niveles_capacidad.items():
                escenario = {
                    'id': len(self.escenarios) + 1,
                    'beta_nivel': nombre_beta,
                    'beta_valor': valor_beta,
                    'capacidad_nivel': nombre_cap,
                    'capacidad_valor': valor_cap
                }
                self.escenarios.append(escenario)
        
        print(f"\n✓ {len(self.escenarios)} escenarios experimentales generados")
        
        return self.escenarios
    
    def ejecutar_experimento(self, verbose=True):
        """
        Ejecuta los 9 escenarios del diseño factorial.
        
        Args:
            verbose: Si True, muestra progreso detallado
        """
        print("\n" + "="*80)
        print("EJECUTANDO EXPERIMENTO FACTORIAL")
        print("="*80)
        
        self.resultados = []
        
        # Crear ambiente Gurobi silencioso
        with gp.Env(empty=True) as env:
            env.setParam('OutputFlag', 0)  # Silenciar salida
            env.setParam('TimeLimit', 300)  # 5 minutos por escenario
            env.start()
            
            for i, escenario in enumerate(self.escenarios, 1):
                if verbose:
                    print(f"\n[{i}/{len(self.escenarios)}] Escenario {escenario['id']}: " +
                          f"β={escenario['beta_nivel']}, Capacidad={escenario['capacidad_nivel']}")
                
                # Modificar datos para este escenario
                data_escenario = deepcopy(self.data_base)
                data_escenario['parameters']['beta_1'] = escenario['beta_valor']
                data_escenario['parameters']['transport_capacity_per_period'] = escenario['capacidad_valor']
                
                # Guardar datos temporales
                temp_file = f'temp_escenario_{escenario["id"]}.json'
                with open(temp_file, 'w', encoding='utf-8') as f:
                    json.dump(data_escenario, f, indent=2)
                
                # Ejecutar optimización
                try:
                    with FoodDonationOptimizer(env) as optimizer:
                        optimizer.load_data_from_json(temp_file)
                        optimizer.build_model()
                        status = optimizer.optimize()
                        
                        if status == GRB.OPTIMAL:
                            metrics = optimizer.get_metrics()
                            
                            resultado = {
                                **escenario,
                                **metrics,
                                'status': 'OPTIMAL'
                            }
                            
                            if verbose:
                                print(f"    ✓ Beneficio: ${metrics['objetivo']:,.2f}")
                                print(f"    ✓ Cumplimiento: {metrics['tasa_cumplimiento']:.2f}%")
                                print(f"    ✓ Subcontratación: {metrics['pct_subcontratacion']:.2f}%")
                        else:
                            resultado = {
                                **escenario,
                                'status': 'INFEASIBLE'
                            }
                            if verbose:
                                print(f"    ✗ Modelo infactible")
                    
                    self.resultados.append(resultado)
                
                except Exception as e:
                    print(f"    ✗ Error: {e}")
                    resultado = {
                        **escenario,
                        'status': 'ERROR',
                        'error': str(e)
                    }
                    self.resultados.append(resultado)
                
                finally:
                    # Limpiar archivo temporal
                    if os.path.exists(temp_file):
                        os.remove(temp_file)
        
        print("\n" + "="*80)
        print("EXPERIMENTO COMPLETADO")
        print("="*80)
        print(f"✓ {len([r for r in self.resultados if r.get('status') == 'OPTIMAL'])} escenarios resueltos óptimamente")
        print(f"✗ {len([r for r in self.resultados if r.get('status') != 'OPTIMAL'])} escenarios con problemas")
    
    def crear_dataframe_resultados(self):
        """
        Convierte resultados a DataFrame para análisis.
        """
        df = pd.DataFrame(self.resultados)
        
        # Filtrar solo resultados óptimos
        df_optimo = df[df['status'] == 'OPTIMAL'].copy()
        
        # Ordenar por niveles
        orden_beta = ['Bajo', 'Medio', 'Alto']
        orden_cap = ['Limitada', 'Estándar', 'Expandida']
        
        df_optimo['beta_nivel'] = pd.Categorical(df_optimo['beta_nivel'], categories=orden_beta, ordered=True)
        df_optimo['capacidad_nivel'] = pd.Categorical(df_optimo['capacidad_nivel'], categories=orden_cap, ordered=True)
        
        df_optimo = df_optimo.sort_values(['beta_nivel', 'capacidad_nivel'])
        
        self.df_resultados = df_optimo
        return df_optimo
    
    def calcular_suma_cuadrados(self, variable_respuesta='objetivo'):
        """
        Calcula la descomposición de suma de cuadrados para ANOVA.
        
        Args:
            variable_respuesta: Variable a analizar ('objetivo', 'tasa_cumplimiento', 'pct_subcontratacion')
        
        Returns:
            dict: Suma de cuadrados y eta cuadrado
        """
        df = self.df_resultados
        
        # Gran media
        gran_media = df[variable_respuesta].mean()
        
        # Suma total de cuadrados
        SS_total = ((df[variable_respuesta] - gran_media) ** 2).sum()
        
        # Efecto principal de β
        medias_beta = df.groupby('beta_nivel')[variable_respuesta].mean()
        n_por_beta = df.groupby('beta_nivel').size()
        SS_beta = sum(n_por_beta * (medias_beta - gran_media) ** 2)
        
        # Efecto principal de Capacidad
        medias_cap = df.groupby('capacidad_nivel')[variable_respuesta].mean()
        n_por_cap = df.groupby('capacidad_nivel').size()
        SS_cap = sum(n_por_cap * (medias_cap - gran_media) ** 2)
        
        # Efecto de interacción
        medias_interaccion = df.groupby(['beta_nivel', 'capacidad_nivel'])[variable_respuesta].mean()
        
        SS_interaccion = 0
        for (beta_niv, cap_niv), media_celda in medias_interaccion.items():
            efecto_esperado = medias_beta[beta_niv] + medias_cap[cap_niv] - gran_media
            SS_interaccion += (media_celda - efecto_esperado) ** 2
        
        # Residuales (en este caso determinístico, debería ser 0)
        SS_residual = SS_total - SS_beta - SS_cap - SS_interaccion
        
        # Eta cuadrado (tamaño del efecto)
        eta2_beta = SS_beta / SS_total if SS_total > 0 else 0
        eta2_cap = SS_cap / SS_total if SS_total > 0 else 0
        eta2_interaccion = SS_interaccion / SS_total if SS_total > 0 else 0
        
        resultados = {
            'SS_total': SS_total,
            'SS_beta': SS_beta,
            'SS_capacidad': SS_cap,
            'SS_interaccion': SS_interaccion,
            'SS_residual': SS_residual,
            'eta2_beta': eta2_beta,
            'eta2_capacidad': eta2_cap,
            'eta2_interaccion': eta2_interaccion
        }
        
        return resultados
    
    def generar_graficos_interaccion(self, output_file='graficos_interaccion.png'):
        """
        Genera gráficos de interacción para las tres variables de respuesta.
        AHORA CON ETIQUETAS EN INGLÉS.
        """
        from matplotlib.ticker import FuncFormatter

        df = self.df_resultados.copy()
        # Beneficio en miles de USD (COP 4,052.86 por USD)
        df['beneficio_usd_miles'] = df['objetivo'] / COP_PER_USD / 1000.0

        orden_beta = ['Bajo', 'Medio', 'Alto']
        orden_cap = ['Limitada', 'Estándar', 'Expandida']
        valores_beta = df.groupby('beta_nivel')['beta_valor'].first()
        valores_cap = df.groupby('capacidad_nivel')['capacidad_valor'].first()
        nombre_beta = {'Bajo': 'low', 'Medio': 'medium', 'Alto': 'high'}
        nombre_cap = {'Limitada': 'Limited', 'Estándar': 'Standard', 'Expandida': 'Expanded'}

        # Tres tonos de azul (claro -> oscuro) y marcadores distintos. Los marcadores
        # se dibujan de mayor a menor para que se vean aunque las líneas coincidan.
        estilo = {
            'Bajo':  dict(color='#8fbcef', marker='o', markersize=12, linestyle='-',  zorder=3),
            'Medio': dict(color='#2f7fd8', marker='s', markersize=8.5, linestyle='--', zorder=4),
            'Alto':  dict(color='#0b2f66', marker='^', markersize=7,  linestyle=':',  zorder=5),
        }

        paneles = [
            ('Net benefit', 'Net benefit (USD thousands)', 'beneficio_usd_miles'),
            ('Compliance rate', 'Compliance rate (%)', 'tasa_cumplimiento'),
            ('Outsourcing', 'Outsourcing (% of available food)', 'pct_subcontratacion'),
        ]

        plt.rcParams.update({'font.size': 10, 'font.family': 'DejaVu Sans'})
        cm = 1 / 2.54
        fig, axes = plt.subplots(3, 1, figsize=(16 * cm, 19 * cm), sharex=True)

        for ax, (titulo, ylabel, col) in zip(axes, paneles):
            for b in orden_beta:
                d = df[df['beta_nivel'] == b].set_index('capacidad_nivel').loc[orden_cap]
                ax.plot(range(3), d[col].values, linewidth=1.8,
                        markeredgecolor='white', markeredgewidth=0.8,
                        label=f"β {nombre_beta[b]} ({valores_beta[b]:g})", **estilo[b])
            ax.set_title(titulo, fontsize=11, fontweight='bold', loc='left')
            ax.set_ylabel(ylabel, fontsize=10)
            ax.set_ylim(bottom=0, top=ax.get_ylim()[1] * 1.08)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
            ax.tick_params(labelsize=10)
            ax.grid(True, axis='y', color='#dddddd', linewidth=0.6)
            ax.set_axisbelow(True)
            for s in ('top', 'right'):
                ax.spines[s].set_visible(False)

        axes[-1].set_xticks(range(3))
        axes[-1].set_xticklabels([f"{nombre_cap[c]} ({valores_cap[c]:,.0f})" for c in orden_cap])
        axes[-1].set_xlim(-0.3, 2.3)
        axes[-1].set_xlabel('Transport capacity (kg/day)', fontsize=10)

        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper center', ncol=3, fontsize=10,
                   frameon=False, bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(output_file, dpi=300)
        plt.close(fig)
        print(f"\n✓ Interaction plots saved to: {output_file}")
        
        return fig
    
    def calcular_matriz_elasticidad(self):
        """
        Calcula la matriz de elasticidad: incremento porcentual del beneficio
        al pasar de capacidad Estándar a Expandida, bajo distintos niveles de β.
        """
        print("\n" + "="*80)
        print("MATRIZ DE ELASTICIDAD / MULTIPLICADORES DE EFECTO")
        print("="*80)
        print("\nIncremento porcentual del beneficio neto al expandir la flota")
        print("(de Capacidad Estándar a Capacidad Expandida)")
        print("-"*80)
        
        elasticidades = {}
        
        for beta_nivel in ['Bajo', 'Medio', 'Alto']:
            # Beneficio con capacidad Estándar
            obj_estandar = self.df_resultados[
                (self.df_resultados['beta_nivel'] == beta_nivel) &
                (self.df_resultados['capacidad_nivel'] == 'Estándar')
            ]['objetivo'].values[0]
            
            # Beneficio con capacidad Expandida
            obj_expandida = self.df_resultados[
                (self.df_resultados['beta_nivel'] == beta_nivel) &
                (self.df_resultados['capacidad_nivel'] == 'Expandida')
            ]['objetivo'].values[0]
            
            # Incremento porcentual
            if obj_estandar > 0:
                incremento_pct = ((obj_expandida - obj_estandar) / obj_estandar) * 100
            else:
                incremento_pct = 0
            
            elasticidades[beta_nivel] = {
                'obj_estandar': obj_estandar,
                'obj_expandida': obj_expandida,
                'incremento_absoluto': obj_expandida - obj_estandar,
                'incremento_porcentual': incremento_pct
            }
            
            print(f"\nβ {beta_nivel}:")
            print(f"  Beneficio (Capacidad Estándar):  ${obj_estandar:>15,.2f}")
            print(f"  Beneficio (Capacidad Expandida): ${obj_expandida:>15,.2f}")
            print(f"  Incremento absoluto:             ${elasticidades[beta_nivel]['incremento_absoluto']:>15,.2f}")
            print(f"  Incremento porcentual:           {incremento_pct:>15.2f}%")
        
        # Análisis comparativo
        print("\n" + "="*80)
        print("ANÁLISIS COMPARATIVO DE ELASTICIDADES")
        print("="*80)
        
        incrementos = [elasticidades[nivel]['incremento_porcentual'] for nivel in ['Bajo', 'Medio', 'Alto']]
        
        if incrementos[2] > incrementos[0] * 1.5:  # Si Alto es 50% mayor que Bajo
            print("\n✓ INTERACCIÓN DETECTADA:")
            print("  El retorno de expandir la flota es sustancialmente mayor cuando")
            print("  los incentivos fiscales son elevados. Los beneficios tributarios")
            print("  actúan como CATALIZADOR para la inversión en capacidad propia.")
        else:
            print("\n✓ EFECTO ADITIVO:")
            print("  El retorno de expandir la flota es relativamente constante")
            print("  independientemente del nivel de incentivo fiscal.")
        
        self.elasticidades = elasticidades
        return elasticidades
    
    def generar_informe_completo(self, output_file='informe_experimento_factorial.txt'):
        """
        Genera un informe de texto completo con todos los resultados.
        """
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("INFORME EXPERIMENTO FACTORIAL 3² - INTERACCIÓN β × CAPACIDAD\n")
            f.write("="*80 + "\n\n")
            
            f.write("DISEÑO EXPERIMENTAL\n")
            f.write("-"*80 + "\n")
            f.write(f"Factor 1: Beneficio Fiscal (β) - 3 niveles\n")
            f.write(f"Factor 2: Capacidad de Transporte - 3 niveles\n")
            f.write(f"Total de escenarios: {len(self.escenarios)}\n\n")
            
            f.write("NIVELES FACTORIALES\n")
            f.write("-"*80 + "\n")
            f.write("Beneficio Fiscal (β):\n")
            for nivel, valor in self.niveles_beta.items():
                f.write(f"  {nivel}: {valor:.4f}\n")
            
            f.write("\nCapacidad de Transporte:\n")
            for nivel, valor in self.niveles_capacidad.items():
                f.write(f"  {nivel}: {valor:.2f} kg\n")
            
            f.write("\n" + "="*80 + "\n")
            f.write("RESULTADOS POR ESCENARIO\n")
            f.write("="*80 + "\n\n")
            
            for _, row in self.df_resultados.iterrows():
                f.write(f"Escenario {row['id']}: β={row['beta_nivel']}, Cap={row['capacidad_nivel']}\n")
                f.write(f"  Beneficio Neto:        ${row['objetivo']:>15,.2f}\n")
                f.write(f"  Tasa Cumplimiento:     {row['tasa_cumplimiento']:>15.2f}%\n")
                f.write(f"  % Subcontratación:     {row['pct_subcontratacion']:>15.2f}%\n")
                f.write(f"  Total Donado:          {row['total_donado']:>15,.2f} kg\n")
                f.write(f"  Total Desperdiciado:   {row['total_desperdiciado']:>15,.2f} kg\n\n")
            
            f.write("="*80 + "\n")
            f.write("ANÁLISIS DE EFECTOS (ETA CUADRADO)\n")
            f.write("="*80 + "\n\n")
            
            for var in ['objetivo', 'tasa_cumplimiento', 'pct_subcontratacion']:
                ss = self.calcular_suma_cuadrados(var)
                f.write(f"{var.upper().replace('_', ' ')}:\n")
                f.write(f"  η² (β):              {ss['eta2_beta']:>10.4f} ({ss['eta2_beta']*100:.2f}%)\n")
                f.write(f"  η² (Capacidad):      {ss['eta2_capacidad']:>10.4f} ({ss['eta2_capacidad']*100:.2f}%)\n")
                f.write(f"  η² (Interacción):    {ss['eta2_interaccion']:>10.4f} ({ss['eta2_interaccion']*100:.2f}%)\n\n")
            
            f.write("="*80 + "\n")
            f.write("MATRIZ DE ELASTICIDAD\n")
            f.write("="*80 + "\n\n")
            
            for beta_nivel, datos in self.elasticidades.items():
                f.write(f"β {beta_nivel}:\n")
                f.write(f"  Incremento al expandir flota: {datos['incremento_porcentual']:.2f}%\n\n")
        
        print(f"\n✓ Informe completo guardado en: {output_file}")
    
    def exportar_resultados_excel(self, output_file='resultados_experimento.xlsx'):
        """
        Exporta todos los resultados a un archivo Excel con múltiples hojas.
        """
        with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
            # Hoja 1: Resultados completos
            self.df_resultados.to_excel(writer, sheet_name='Resultados', index=False)
            
            # Hoja 2: Matriz de beneficios (tabla pivote)
            pivot_beneficio = self.df_resultados.pivot(
                index='capacidad_nivel',
                columns='beta_nivel',
                values='objetivo'
            )
            pivot_beneficio.to_excel(writer, sheet_name='Beneficio_Neto')
            
            # Hoja 3: Matriz de cumplimiento
            pivot_cumplimiento = self.df_resultados.pivot(
                index='capacidad_nivel',
                columns='beta_nivel',
                values='tasa_cumplimiento'
            )
            pivot_cumplimiento.to_excel(writer, sheet_name='Tasa_Cumplimiento')
            
            # Hoja 4: Matriz de subcontratación
            pivot_subcontrat = self.df_resultados.pivot(
                index='capacidad_nivel',
                columns='beta_nivel',
                values='pct_subcontratacion'
            )
            pivot_subcontrat.to_excel(writer, sheet_name='Subcontratacion')
            
            # Hoja 5: Eta cuadrado
            eta_data = []
            for var in ['objetivo', 'tasa_cumplimiento', 'pct_subcontratacion']:
                ss = self.calcular_suma_cuadrados(var)
                eta_data.append({
                    'Variable': var,
                    'η² Beta': ss['eta2_beta'],
                    'η² Capacidad': ss['eta2_capacidad'],
                    'η² Interacción': ss['eta2_interaccion']
                })
            
            df_eta = pd.DataFrame(eta_data)
            df_eta.to_excel(writer, sheet_name='Eta_Cuadrado', index=False)
        
        print(f"\n✓ Resultados exportados a Excel: {output_file}")


# ==============================================================================
# FUNCIÓN PRINCIPAL
# ==============================================================================

def main():
    """
    Función principal para ejecutar el experimento factorial completo.
    """
    print("\n" + "="*80)
    print(" " * 20 + "EXPERIMENTO FACTORIAL 3²")
    print(" " * 10 + "Interacción: Incentivos Fiscales × Capacidad de Transporte")
    print("="*80 + "\n")
    
    # Verificar que existe el archivo de datos
    instance_file = os.path.join(INSTANCE_DIR, 'instance_distance_exp.json')
    if not os.path.exists(instance_file):
        print(f"❌ ERROR: No se encontró el archivo '{instance_file}'")
        print("   Por favor, asegúrate de que el archivo de datos esté en el directorio actual.")
        return
    
    # Crear experimento
    experimento = ExperimentoFactorial(instance_file)
    
    # Definir niveles factoriales
    experimento.definir_niveles_factoriales()
    
    # Generar escenarios
    experimento.generar_escenarios()
    
    # Ejecutar experimento
    print("\n⏳ Iniciando ejecución del experimento...")
    print("   (Esto puede tomar varios minutos)")
    
    start_time = time.time()
    experimento.ejecutar_experimento(verbose=True)
    elapsed = time.time() - start_time
    
    print(f"\n✓ Experimento completado en {elapsed/60:.2f} minutos")
    
    # Crear DataFrame de resultados
    df_resultados = experimento.crear_dataframe_resultados()
    
    print("\n" + "="*80)
    print("RESUMEN DE RESULTADOS")
    print("="*80)
    print(df_resultados[['beta_nivel', 'capacidad_nivel', 'objetivo', 
                         'tasa_cumplimiento', 'pct_subcontratacion']].to_string(index=False))
    
    # Análisis de suma de cuadrados y eta cuadrado
    print("\n" + "="*80)
    print("ANÁLISIS DE EFECTOS - ETA CUADRADO (η²)")
    print("="*80)
    
    for var_nombre, var_col in [('Beneficio Neto', 'objetivo'),
                                 ('Tasa de Cumplimiento', 'tasa_cumplimiento'),
                                 ('% Subcontratación', 'pct_subcontratacion')]:
        print(f"\n{var_nombre}:")
        ss = experimento.calcular_suma_cuadrados(var_col)
        print(f"  η² (Beneficio Fiscal):       {ss['eta2_beta']:.4f} ({ss['eta2_beta']*100:.2f}%)")
        print(f"  η² (Capacidad Transporte):   {ss['eta2_capacidad']:.4f} ({ss['eta2_capacidad']*100:.2f}%)")
        print(f"  η² (Interacción β×Cap):      {ss['eta2_interaccion']:.4f} ({ss['eta2_interaccion']*100:.2f}%)")
        
        if ss['eta2_interaccion'] > 0.10:
            print(f"  → INTERACCIÓN SIGNIFICATIVA DETECTADA (η² > 10%)")
    
    # Generar gráficos de interacción (INGLÉS)
    print("\n" + "="*80)
    print("GENERANDO GRÁFICOS DE INTERACCIÓN")
    print("="*80)
    experimento.generar_graficos_interaccion('graficos_interaccion.png')
    
    # Calcular matriz de elasticidad
    experimento.calcular_matriz_elasticidad()
    
    # Generar informe completo
    print("\n" + "="*80)
    print("GENERANDO INFORMES")
    print("="*80)
    experimento.generar_informe_completo('informe_experimento_factorial.txt')
    
    # Exportar a Excel
    experimento.exportar_resultados_excel('resultados_experimento_factorial.xlsx')
    
    # Resumen final
    print("\n" + "="*80)
    print("CONCLUSIONES DEL EXPERIMENTO")
    print("="*80)
    
    # Verificar si hay interacción
    ss_obj = experimento.calcular_suma_cuadrados('objetivo')
    
    if ss_obj['eta2_interaccion'] > 0.15:
        print("\n✓ HIPÓTESIS ALTERNATIVA CONFIRMADA:")
        print("  Existe una interacción significativa entre el beneficio fiscal y")
        print("  la capacidad de transporte. El valor económico de expandir la flota")
        print("  aumenta cuando los incentivos fiscales son más elevados.")
        print("\n  → Los incentivos fiscales actúan como CATALIZADOR para la inversión")
        print("    en capacidad logística propia.")
    else:
        print("\n✓ HIPÓTESIS NULA:")
        print("  No se detectó una interacción fuerte entre los factores.")
        print("  Los efectos son principalmente aditivos.")
    
    print("\n" + "="*80)
    print("ARCHIVOS GENERADOS:")
    print("="*80)
    print("  1. graficos_interaccion.png          - Gráficos de interacción (en inglés)")
    print("  2. informe_experimento_factorial.txt - Informe completo en texto")
    print("  3. resultados_experimento_factorial.xlsx - Resultados en Excel")
    print("\n✓ Experimento completado exitosamente")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
