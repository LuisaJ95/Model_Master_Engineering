# %%
"""
Regenera las figuras en USD a partir de resultados ya guardados (no resuelve ningún modelo):
  - graficos_interaccion.png (Escenario 3, Exp_3.py) desde resultados_experimento_factorial.xlsx
  - sensitivity_results/main_effects_plot.png (Figura 6, analisys_sensibi.py) desde main_effects.csv
Antes de guardar verifica los valores en USD; también exporta las tablas en USD usadas.
Uso (desde V2/): python regenerar_figuras.py
"""
import io
import os
import contextlib
import pandas as pd
import matplotlib
matplotlib.use('Agg')

AQUI = os.path.dirname(os.path.abspath(__file__))
os.chdir(AQUI)

with contextlib.redirect_stdout(io.StringIO()):
    import Exp_3
    import analisys_sensibi

COP_PER_USD = Exp_3.COP_PER_USD
INSTANCIA = os.path.join(Exp_3.INSTANCE_DIR, 'instance_distance_exp.json')

# %% Escenario 3: figura de interacción
df = pd.read_excel('resultados_experimento_factorial.xlsx', sheet_name='Resultados')
assert len(df) == 9 and (df['status'] == 'OPTIMAL').all()
assert sorted(df['beta_valor'].round(3)) == sorted([0.037] * 3 + [0.37] * 3 + [0.95] * 3)

df['beneficio_usd'] = df['objetivo'] / COP_PER_USD
tabla = df.pivot(index='capacidad_nivel', columns='beta_nivel', values='beneficio_usd')
tabla = tabla.loc[['Limitada', 'Estándar', 'Expandida'], ['Bajo', 'Medio', 'Alto']]
print("Escenario 3: beneficio neto (USD)")
print(tabla.round(2).to_string())

# Verificaciones: β medio + capacidad estándar = caso base (Tabla 24 en USD)
medio_std = round(tabla.loc['Estándar', 'Medio'], 2)
assert medio_std == 124778.66, medio_std
# β alto con capacidad estándar = corrida 9 de la validación 2 (mismo β = 0.95, base)
v2 = pd.read_csv('validation2_components.csv')
alto_v2 = v2.loc[v2['run'] == v2['run'].iloc[8], 'objective_value_usd'].iloc[0]
assert abs(tabla.loc['Estándar', 'Alto'] - alto_v2) < 0.01, (tabla.loc['Estándar', 'Alto'], alto_v2)
print(f"✓ β medio, capacidad estándar = USD {medio_std:,.2f}")
print(f"✓ β alto, capacidad estándar = USD {alto_v2:,.2f} (igual a validación 2, corrida 9)")

df[['beta_nivel', 'beta_valor', 'capacidad_nivel', 'capacidad_valor', 'objetivo', 'beneficio_usd',
    'tasa_cumplimiento', 'pct_subcontratacion']].to_csv('exp3_resultados_usd.csv', index=False,
                                                        encoding='utf-8-sig')

with contextlib.redirect_stdout(io.StringIO()):
    exp = Exp_3.ExperimentoFactorial(INSTANCIA)
exp.df_resultados = df
exp.generar_graficos_interaccion('graficos_interaccion.png')

# %% Figura 6: efectos principales
with contextlib.redirect_stdout(io.StringIO()):
    an = analisys_sensibi.SensitivityAnalyzer(INSTANCIA, n_processes=1)
me = pd.read_csv(an.results_dir / 'main_effects.csv')
assert (me['count'] == 3125).all() and len(me) == 30
me['avg_objective_usd'] = me['avg_objective'] / COP_PER_USD
me['one_at_a_time_usd'] = me['objective_one_at_a_time'] / COP_PER_USD
# Un factor a la vez, todo en su base = caso base
base_ofat = me.loc[(me['parameter'] == 'beta') & (me['level'] == 1.0), 'one_at_a_time_usd'].iloc[0]
assert round(base_ofat, 2) == 124778.66, base_ofat
print("\nFigura 6: beneficio neto medio por nivel (USD)")
print(me.pivot(index='parameter', columns='level', values='avg_objective_usd')
      .loc[an.param_names].round(2).to_string())
me.to_csv(an.results_dir / 'main_effects_usd.csv', index=False, encoding='utf-8-sig')
an.plot_main_effects(me)
print(f"\n✓ Main effects plot saved to: {an.results_dir / 'main_effects_plot.png'}")
