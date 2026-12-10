class Constraint:
    def __init__(self, constraint_type):
        self.constraint_type = constraint_type

    def __repr__(self):
        return f"{self.__class__.__name__}(constraint_type={self.constraint_type!r})"


class FormulaConstraint(Constraint):
    def __init__(self, constraint_type, arguments, result):
        self.constraint_type = constraint_type
        self.arguments = arguments
        self.result = result

    def __repr__(self):
        return (f"Constraint(constraint_type={self.constraint_type}, "
                f"\n     arguments={self.arguments}, "
                f"\n     result={self.result})")
