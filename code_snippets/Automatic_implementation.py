class DualNumber():
    def __init__(self, x, dx):
        self.x = x
        self.dx = dx
    
    def __add__(self, other):
        x = self.x + other.x
        dx = self.dx + other.dx
        return DualNumber(x, dx)

    def __sub__(self, other):
        x = self.x - other.x
        dx = self.dx - other.dx
        return DualNumber(x, dx)

    def __mul__(self, other):
        x = self.x * other.x
        dx = (self.dx * other.x) + (self.x * other.dx)
        return DualNumber(x, dx)

    def __truediv__(self, other):
        x = self.x / other.x
        dx = ((self.dx * other.x) - (self.x * other.dx)) / other.x**2
        return DualNumber(x, dx)