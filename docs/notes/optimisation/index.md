# Optimisation

How models find good parameters: minimising an objective function.

**Prerequisites:** [Foundations](../foundations/index.md).

```{toctree}
:maxdepth: 1

1.1 Gradient descent <gradient_descent>
1.2 Newton's method <newtons_method>
```

## Planned

The full reading order for this section is: gradient descent, convexity, Newton's method,
quasi-Newton methods, then momentum and adaptive methods. Each one answers a problem raised by the
one before.

1. Convexity (`convexity.ipynb`): when a minimum is global; the Hessian test for convexity. Read
   between gradient descent and Newton's method.
2. Quasi-Newton methods (`quasi_newton.ipynb`): BFGS, L-BFGS
3. Momentum and adaptive methods (`momentum_and_adaptive.ipynb`): momentum, RMSProp, Adam
