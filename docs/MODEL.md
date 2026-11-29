# The model and the replica-symmetric equations

This note collects, in one place, the model, the zero-temperature
replica-symmetric (RS) saddle equations, the exact test geometry and the
numerical conventions implemented in `src/focal_replica/`.  Equation labels
refer to the manuscript.

## 1. Data-generating process

Independent Gaussian inputs and a logistic teacher (section 2.1):

$$
\boldsymbol x_i \sim \mathcal N(\boldsymbol 0, I_d),\qquad
t_i = \frac{\boldsymbol w_*^{\mathsf T}\boldsymbol x_i}{\sqrt d},
\qquad \frac{\|\boldsymbol w_*\|^2}{d}=r>0,
$$

$$
P_0(y_i\mid t_i)=\sigma\!\big(y_i(2t_i+B)\big),\qquad
\sigma(u)=\frac{1}{1+e^{-u}}.
$$

The population positive-class proportion is

$$
\pi=\Pr(y=+1)=\int D s\;\sigma\!\big(2\sqrt r\,s+B\big),
$$

where $Ds$ is the standard normal measure.  It is strictly increasing in $B$,
so `teacher.bias_for_proportion(pi, r)` inverts it by a scalar root search.

## 2. Focal loss

With margin $u=yz$, $p=\sigma(u)$, $s=\sigma(-u)=1-p$ and
$L=\log(1+e^{-u})=-\log p$,

$$
\ell_\gamma(u)=-(1-p)^\gamma\log p=s^\gamma L,\qquad \gamma\ge 0 .
$$

The derivatives used by the saddle equations (appendix A.1) are

$$
\ell_\gamma'(u)=-s^\gamma\big(s+\gamma pL\big),\qquad
\ell_\gamma''(u)=p\,s^\gamma\big[s(1+2\gamma)+\gamma(\gamma p-s)L\big],
$$

and the explicit focusing derivative is

$$
\partial_\gamma \ell_\gamma'(u)=\log(s)\,\ell_\gamma'(u)-s^\gamma pL .
$$

The positive training force is $h_\gamma(u)=-\ell_\gamma'(u)>0$, bounded by
$h_\gamma(u)\le 1+\gamma/e$.  The scalar proximal map solves

$$
u=\omega+V h_\gamma(u),\qquad \omega = y\omega,
$$

with $u=yP_V$.  It is unique whenever

$$
V\rho_\gamma<1,\qquad \rho_\gamma=\max\Big(0,-\inf_u\ell_\gamma''(u)\Big),
$$

the sufficient smooth-proximal condition of appendix A.2.  Outside this
condition the code still solves the stationarity equation but does not certify
the global branch; all stored manuscript solutions satisfy the condition.

## 3. Zero-temperature RS saddle

At zero temperature the RS saddle reduces to four closed equations for
$(m,q,V,b)$ (equation `eq:closed_rs`):

$$
\begin{aligned}
m&=-\alpha rV\left\langle y f^*_{\rm out}\,\ell_\gamma'(u_y)\right\rangle,\\
q&=\frac{m^2}{r}+\alpha V^2\left\langle[\ell_\gamma'(u_y)]^2\right\rangle,\\
\frac1V&=\lambda+\alpha\left\langle
  \frac{\ell_\gamma''(u_y)}{1+V\ell_\gamma''(u_y)}\right\rangle,\\
0&=\left\langle y\ell_\gamma'(u_y)\right\rangle,
\end{aligned}
$$

where the averages are over the shared field $\xi$ and the label $y$:

$$
\omega=\sqrt q\,\xi+b,\qquad
\omega_*=\frac{m}{\sqrt q}\xi,\qquad
V_*=r-\frac{m^2}{q},
$$

$$
\left\langle A\right\rangle
=\int D\xi\sum_{y=\pm1}Z^*_{\rm out}(y;\omega_*,V_*)\,A_y,
$$

and the teacher output weight is

$$
Z^*_{\rm out}(y;\omega_*,V_*)=\int D\zeta\,
P_0(y\mid \omega_*+\sqrt{V_*}\zeta).
$$

The student response and the teacher response are

$$
f_{\rm out}(y,\omega)=\frac{P_V(y,\omega)-\omega}{V},\qquad
f^*_{\rm out}=\partial_{\omega_*}\log Z^*_{\rm out}
=\frac{2y\int D\zeta\,\sigma(yH)\sigma(-yH)}{\int D\zeta\,\sigma(yH)},
\quad H=2(\omega_*+\sqrt{V_*}\zeta)+B .
$$

The implementation evaluates $u_y$ with `loss.prox`, and the force moments

$$
M=\langle f^*_{\rm out}f_{\rm out}\rangle,\qquad
S=\langle f_{\rm out}^2\rangle,
$$

are exposed by `saddle.output_moments`.  They satisfy the exact identity

$$
c^2=\frac{\alpha r M^2}{\alpha r M^2+S},
$$

which is the training-force origin of the near-invariance of the alignment.

## 4. Generalisation and decision geometry

The RS order parameters map to three normalised observables
(equation `eq:normalised_observables`)

$$
a=\sqrt q,\qquad c=\frac{m}{\sqrt{rq}},\qquad \tau=\frac{b}{\sqrt q}.
$$

The test score is

$$
\frac{z}{\sqrt q}=c\,s+\sqrt{1-c^2}\,\xi+\tau,\qquad t=\sqrt r\,s,
$$

and the class-conditional accuracies are (`geometry.conditional_accuracies`)

$$
A_+(c,\tau)=\frac1\pi\int Ds\,p_+(s)\,
  \Phi\!\left(\frac{cs+\tau}{\sqrt{1-c^2}}\right),
$$

$$
A_-(c,\tau)=\frac1{1-\pi}\int Ds\,[1-p_+(s)]\,
  \Phi\!\left(\frac{-cs-\tau}{\sqrt{1-c^2}}\right),
$$

with $p_+(s)=\sigma(2\sqrt r\,s+B)$.  Overall accuracy is
$\pi A_++(1-\pi)A_-$, balanced accuracy is $(A_++A_-)/2$, and the false
positive rate is $1-A_-$.  The ROC is traced by varying $\tau$, and

$$
\mathrm{AUC}(c;r,B)=\int A_+(c,\tau)\,d[-A_-(c,\tau)] .
$$

The exact fixed-$\tau$ derivatives (Price identities) are

$$
\frac{\partial A_+}{\partial c}=\frac{\phi(\tau)\chi}{\pi},\qquad
\frac{\partial A_-}{\partial c}=\frac{\phi(\tau)\chi}{1-\pi},
$$

$$
\frac{\partial A_+}{\partial \tau}=\frac{\phi(\tau)\eta}{\pi},\qquad
\frac{\partial A_-}{\partial \tau}=-\frac{\phi(\tau)(1-\eta)}{1-\pi},
$$

with $\eta=\mathbb E[p_+(s)\mid U=-\tau]$ and
$\chi=\mathbb E[p_+'(s)\mid U=-\tau]$, computed in
`geometry.alignment_derivatives`.  They are the two channels of the recall
response:

$$
\frac{dA_+}{d\gamma}
=\underbrace{\frac{\partial A_+}{\partial c}\frac{dc}{d\gamma}}_{\text{discrimination}}
+\underbrace{\frac{\partial A_+}{\partial\tau}\frac{d\tau}{d\gamma}}_{\text{threshold}} .
$$

## 5. Local RS stability

The AT replicon gain (appendix B) is

$$
\mathcal C=\alpha\left\langle(\partial_\omega P_V-1)^2\right\rangle,
\qquad \lambda_{\rm AT}=1-\mathcal C,
$$

where $\partial_\omega P_V=1/(1+V\ell_\gamma'')$.  Local stability requires
$\lambda_{\rm AT}>0$ together with the proximal regularity condition
$V\rho_\gamma<1$.  `stability.replicon` and `stability.regularity` compute
both; the manuscript branches satisfy them at all 63 stored points.

## 6. Numerical conventions

- **Quadrature.** Expectations use Gauss--Hermite rules for the standard
  normal measure (`quadrature.GaussHermite`).  The saddle solver compares
  orders 80, 160 and 240 and requires changes below $10^{-6}$ in the order
  parameters, conditional accuracies and AT value.
- **Proximal map.** Solved by bracketed bisection on
  $[\omega,\omega+V(1+\gamma/e)]$; the scaled residual
  $|u-\omega-Vh(u)|/(1+|u|+|\omega|)$ is reported and required below
  $10^{-10}$.
- **Saddle acceptance.** Newton/hybr root with multi-start and continuation in
  $\gamma$; acceptance requires the maximum absolute residual below $10^{-8}$
  (the reference solutions reach $\sim10^{-15}$).
- **Stability.** `lambda_AT > 0` and `V * rho_gamma < 1` on every accepted
  point; both are checked independently of the root solve.
- **Finite-dimensional runs.** Sum-loss objective, ridge penalty
  $\lambda\|w\|^2/2$, unpenalised intercept.  Four initialisations
  (zero, two with standard deviation $0.005$, one with $0.5$), L-BFGS-B and a
  trust-region polish, accepted when
  $\|\nabla\mathcal L\|_\infty/\max(1,\|(w,b)\|_\infty)\le 10^{-6}$.  The
  population accuracy is evaluated from the exact Gaussian reduction of
  $(t,z)$, not from a new RS solve.
