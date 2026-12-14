"""Outward enclosures for real-arithmetic proof replay.

Assumptions: finite IEEE binary64 arithmetic with gradual underflow. Matrix
products and reductions use ordinary sums of products (FMA allowed). No TF32
or reduced-precision kernels. All denominators must exclude zero. The checker
rejects nonfinite endpoints. Exponentials use a range-reduced Taylor enclosure.
"""
import math
import torch


# More than 30 binary64 unit roundoffs. A further factor proportional to
# reduction length dominates gamma_(2n) for all lengths used by these graphs.
_EPS = 2.**-48
_TINY = 1.e-280


def _out(v, n=1):
    return v*(1. + (n+1)*_EPS) + _TINY


def _next(x, sign):
    step = torch.nextafter(x.detach(), x.new_full((), sign * math.inf))
    if x.requires_grad:
        return torch.where(x.isfinite(), x + (step - x.detach()), step)
    return step


def binary32_dot_error(magnitude, width):
    """Also enclose ordinary IEEE binary32 dot products, including the bias.

    Each product enters at most width additions. For width <= 4096,
    (width+3)*2^-23 dominates gamma_(width+2). The additive slack guards
    gradual underflow and flushing of tiny intermediate products.
    """
    if (width > 4096 or not bool(torch.isfinite(magnitude.hi).all())
            or bool((magnitude.hi > 1.e30).any())):
        raise ValueError("unsupported dot product")
    return magnitude * ((width + 3) * 2.**-23) + 1.e-28


class Ball:
    """A tensor of simultaneous closed intervals mid ± rad."""
    __slots__ = ('mid','rad')

    def __init__(self, mid, rad=0.):
        if mid.dtype != torch.float64:
            raise TypeError('enclosures require float64')
        self.mid = mid
        # Construct scalars on the device. Copying even a zero from the
        # host with new_tensor invalidates CUDA graph capture.
        radius = rad if isinstance(rad, torch.Tensor) else mid.new_full((), rad)
        self.rad = radius.expand_as(mid)

    @classmethod
    def endpoints(cls, lo, hi):
        mid = torch.where(lo==hi,lo,.5*lo + .5*hi)
        r = torch.maximum(mid-lo,hi-mid)
        return cls(mid, torch.where(lo==hi,0.,_out(r)))

    @property
    def lo(self):
        return torch.where(self.rad==0, self.mid, _next(self.mid-self.rad,-1))

    @property
    def hi(self):
        return torch.where(self.rad==0, self.mid, _next(self.mid+self.rad,1))

    @property
    def T(self):
        return Ball(self.mid.T,self.rad.T)

    @property
    def shape(self):
        return self.mid.shape

    @property
    def device(self):
        return self.mid.device

    def __len__(self):
        return len(self.mid)

    def __getitem__(self,key):
        return Ball(self.mid[key], self.rad[key])

    def _as(self, x):
        if isinstance(x, Ball):
            return x
        return Ball(x if isinstance(x,torch.Tensor) else self.mid.new_full((), x))

    def __neg__(self):
        return Ball(-self.mid,self.rad)

    def __add__(self, other):
        b = self._as(other)
        y = self.mid+b.mid
        return Ball(y,_out(self.rad + b.rad + _EPS*y.abs()))

    __radd__ = __add__

    def __sub__(self, other):
        return self+(-other)

    def __rsub__(self, other):
        return (-self)+other

    def __mul__(self, other):
        b = self._as(other)
        y = self.mid*b.mid
        return Ball(y,_out(self.rad*(b.mid.abs()+b.rad)+self.mid.abs()*b.rad+_EPS*y.abs()))

    __rmul__ = __mul__

    def reciprocal(self):
        m = self.mid.abs()
        y = self.mid.reciprocal()
        gap = torch.where(m>self.rad, m-self.rad, torch.nan)
        return Ball(y,_out(y.abs()*(self.rad/gap + _EPS)))

    def __truediv__(self, other):
        return self*self._as(other).reciprocal()

    def __rtruediv__(self, other):
        return self.reciprocal()*other

    def __matmul__(self, other):
        b = self._as(other)
        n = self.shape[-1]
        mid = self.mid @ b.mid
        # Center's product error is bounded by gamma_(2n) |A| |B|.
        rad = (self.rad + self.mid.abs()*((n+1)*_EPS) + _TINY) @ (b.mid.abs()+b.rad)
        rad = rad + self.mid.abs() @ b.rad
        return Ball(mid, _out(rad,n+1))

    def __rmatmul__(self, other):
        return self._as(other) @ self

    def sum(self, axis=None, keepdim=False):
        mid = self.mid.sum(dim=axis,keepdim=keepdim)
        n = self.mid.numel()//max(mid.numel(),1)
        r = (self.rad + self.mid.abs()*((n+1)*_EPS)).sum(dim=axis,keepdim=keepdim)
        return Ball(mid,_out(r,n+1))

    def abs(self):
        return Ball(self.mid.abs(), self.rad)

    def reshape(self,*shape):
        return Ball(self.mid.reshape(*shape),self.rad.reshape(*shape))

    view = reshape

    def flatten(self,start_dim=0,end_dim=-1):
        return Ball(self.mid.flatten(start_dim,end_dim),self.rad.flatten(start_dim,end_dim))

    def transpose(self,i,j):
        return Ball(self.mid.transpose(i,j),self.rad.transpose(i,j))

    def permute(self,*dims):
        return Ball(self.mid.permute(*dims),self.rad.permute(*dims))

    def clamp_min(self,v):
        return Ball.endpoints(self.lo.clamp_min(v),self.hi.clamp_min(v))

    def clamp_max(self,v):
        return Ball.endpoints(self.lo.clamp_max(v),self.hi.clamp_max(v))

    def square(self):
        return self*self

    def sqrt(self):
        # IEEE binary64 sqrt of nonnegative endpoints, expanded by one ULP.
        lo, hi = self.lo, self.hi
        return Ball.endpoints(_next(lo.clamp_min(0).sqrt(),-1).clamp_min(0),_next(hi.sqrt(),1))

    def exp(self):
        # exp(z) for |z|<=1/2, Taylor through degree 18 with remainder
        # <= 2*(1/2)^19 / 19! < 4e-23. Then square eight times.
        x = self/256
        if not bool((x.abs().hi<=.5).all()):
            raise ArithmeticError('exponential outside certified range')
        y = Ball(torch.ones_like(x.mid))
        for j in range(18,0,-1):
            y = 1 + x*y/j
        y = Ball(y.mid,_out(y.rad + 4e-23))
        for _ in range(8):
            y = y.square()
        return y


def relu_envelope(z: Ball):
    """Enclose ReLU(z) by slope*z + [0, excess] for a stored binary slope."""
    lo, hi = z.lo, z.hi
    slope = torch.where(lo >= 0, 1., torch.where(hi <= 0, 0., hi / (hi - lo))).clamp(0., 1.)
    excess = torch.maximum((Ball(-lo) * slope).hi, ((1 - Ball(slope)) * hi).hi).clamp_min(0.)
    return slope, Ball.endpoints(torch.zeros_like(excess), excess)


def cat(items,dim=0):
    return Ball(torch.cat([a.mid for a in items],dim),torch.cat([a.rad for a in items],dim))


def fresh(radius):
    """Append one independent noise symbol per nonzero radius."""
    i = torch.nonzero(radius.flatten()).flatten()
    z = radius.new_zeros(len(i), radius.numel())
    z[torch.arange(len(i),device=i.device),i] = radius.flatten()[i]
    return Ball(z.view(len(i),*radius.shape))


def where(mask,x,y):
    if not isinstance(x,Ball):
        x = y._as(x)
    y = x._as(y)
    return Ball(torch.where(mask,x.mid,y.mid),torch.where(mask,x.rad,y.rad))


def outward(x: torch.Tensor, dtype: torch.dtype, *, up: bool) -> torch.Tensor:
    """Cast an enclosed endpoint, repairing inward rounding and overflow.

    The step is detached so gradients of the underlying expression survive.
    """
    result = x.to(dtype)
    if x.dtype == dtype:
        return result
    inward = (result > x) if not up else (result < x)
    moved = _next(result.detach(), 1 if up else -1)
    # Avoid inf-inf for finite double values beyond the target range.
    adjusted = torch.where(torch.isfinite(result), result + (moved - result.detach()), moved)
    return torch.where(inward, adjusted, result)


def reduction_error(magnitude: torch.Tensor, terms: int) -> torch.Tensor:
    """Error of a binary64 sum of products, including its magnitude estimate.

    With k products and a bias, a path has at most 2k+3 roundings (including
    separate sign sums). The same bound applies to the computed absolute
    sum. For k <= 2**40, (k+1)*2**-48 exceeds gamma/(1-gamma), with
    gamma=(2k+3)*2**-53/(1-(2k+3)*2**-53). The absolute term covers gradual
    underflow even in the magnitude estimate.
    """
    if magnitude.dtype != torch.float64 or not 0 <= terms <= 2**40:
        raise ArithmeticError("unsupported reduction precision or length")
    return magnitude * ((terms + 1) * _EPS) + _TINY


def add_lower(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Directed addition preserving exact zero identities."""
    value = a.double() + b.double()
    exact = (a == 0) | (b == 0)
    return outward(torch.where(exact, value, _next(value, -1)), a.dtype, up=False)


def linear_lower(coeff: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """Outward lower endpoint of a dot product over a box, last axis.

    Cap the temporary product tensor even for full symbolic relations.
    """
    if coeff.ndim == 3 and coeff.numel() > 2**22:
        chunk = max(1, 2**22 // (coeff.size(0) * coeff.size(-1)))
        if chunk < coeff.size(1) and lo.size(-2) == hi.size(-2) == 1:
            return torch.cat([linear_lower(c, lo, hi) for c in coeff.split(chunk, 1)], 1)
    chosen = torch.where(coeff >= 0, lo, hi)
    values = coeff.double() * chosen.double()
    error = reduction_error(values.abs().sum(-1), values.size(-1))
    lower = _next(values.sum(-1) - error, -1)
    exact_zero = ((coeff == 0) | (chosen == 0)).all(-1)
    return outward(torch.where(exact_zero, 0., lower), coeff.dtype, up=False)


def guarded_coefficients(
    coefficients: Ball, lo: torch.Tensor, hi: torch.Tensor, dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pay for coefficient errors in the intercept over signed coordinates.

    Directed rounding of coefficients alone reverses direction at negative
    inputs. Use the actual coefficient stored in dtype and charge its maximum
    deviation, including conversion error, times max(|lo|, |hi|).
    """
    rounded = coefficients.mid.to(dtype)
    error = coefficients.rad + (rounded.double() - coefficients.mid).abs()
    scale = torch.maximum(lo.abs(), hi.abs()).double()
    guard = (error * scale).sum(-1)
    return rounded, guard + reduction_error(guard, error.size(-1))
