class Function:
    def __init__(self, f, df_dx):
        self.f = f
        self.df_dx = df_dx

class CompositeFunction:
    def __init__(self, *funcs):
        self.funcs = funcs
    
    def f(self, x):
        if len(self.funcs) == 0:
            return x
        f = self.funcs[0].f
        g = CompositeFunction(*self.funcs[1:]).f
        return f(g(x))

    def df_dx(self, x):
        if len(self.funcs) == 0:
            return 1
        f_prime = self.funcs[0].df_dx
        g = CompositeFunction(*self.funcs[1:]).f
        g_prime = CompositeFunction(*self.funcs[1:]).df_dx
        return f_prime(g(x)) * g_prime(x)