import ctypes
import numpy as np
import os

class ExportParetoPoint(ctypes.Structure):
    _fields_ = [
        ("complexity", ctypes.c_int),
        ("mse_fp32", ctypes.c_float),
        ("mse_fp64", ctypes.c_double),
        ("formula", ctypes.c_char * 256)
    ]

class SymbolicRegressor:
    """
    UNS-Engine Production-Ready Symbolic Regressor (PySR/scikit-learn Compatible)
    """
    def __init__(self, population_size=16384, generations=60, num_threads=8):
        self.population_size = population_size
        self.generations = generations
        self.num_threads = num_threads
        
        lib_path = os.path.abspath("./libuns.so")
        self._lib = ctypes.CDLL(lib_path)
        
        self._fit_func = self._lib.run_uns_fit_export
        self._fit_func.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ExportParetoPoint),
            ctypes.c_int
        ]
        self._fit_func.restype = ctypes.c_int
        self.pareto_results_ = []

    def fit(self, X, y):
        X = np.ascontiguousarray(X, dtype=np.float32)
        y = np.ascontiguousarray(y, dtype=np.float32)
        
        n_samples, n_features = X.shape
        max_capacity = 20
        out_pareto = (ExportParetoPoint * max_capacity)()
        
        X_ptr = X.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        y_ptr = y.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        
        pareto_count = self._fit_func(
            X_ptr, y_ptr,
            n_samples, n_features,
            self.population_size, self.generations, self.num_threads,
            out_pareto, max_capacity
        )
        
        self.pareto_results_ = []
        for i in range(pareto_count):
            pt = out_pareto[i]
            self.pareto_results_.append({
                "complexity": pt.complexity,
                "mse_fp32": pt.mse_fp32,
                "mse_fp64": pt.mse_fp64,
                "formula": pt.formula.decode('utf-8')
            })
        return self

    def print_pareto_spectrum(self):
        print("=================================================================================")
        print("  ★ PYTHON PARETO SPECTRUM (UNS-ENGINE C++ BACKEND OUTPUT)             ")
        print("=================================================================================")
        print(f"{'Complexity':<12} {'FP32 MSE':<16} {'FP64 MSE':<16}    Formula")
        print("---------------------------------------------------------------------------------")
        for pt in self.pareto_results_:
            print(f"{pt['complexity']:<10} ops    {pt['mse_fp32']:<14.6f}    {pt['mse_fp64']:<14.6f}    {pt['formula']}")
        print("=================================================================================")
