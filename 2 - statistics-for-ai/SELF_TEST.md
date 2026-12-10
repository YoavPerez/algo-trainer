# Module 2 Self-Test — Statistics for AI

Take this **after finishing the notebooks, before the project**. Closed-book. Passing bar: **7/8**.

These questions test the *ideas* the rest of the course is built on — every one of them comes back in Modules 3–9. One line of arithmetic is fine; pages of it mean you've missed the point.

---

**Q1.** A sensor reports "accuracy ±2 cm". Why is that statement nearly useless to an estimator, and what would you need to know instead?

<details><summary>Answer</summary>

It doesn't say what the number is (1σ? 3σ? max error?), whether the error is a bias or random, whether it's correlated over time or between axes, or the distribution shape (outliers?). An estimator needs a noise *model*: distribution (e.g., Gaussian), its covariance, bias, and correlation structure.
</details>

**Q2.** Why does the Central Limit Theorem make Gaussian noise models reasonable for many sensors, and why does it *not* help with a GPS receiver in a city canyon?

<details><summary>Answer</summary>

Sensor noise is often the sum of many small independent effects → approximately Gaussian. Multipath in a city produces occasional large, one-sided, non-independent errors — a heavy-tailed / bimodal mixture, not a sum of small effects. A Gaussian model will treat these as near-impossible and be dragged by them.
</details>

**Q3.** Gradient descent uses only the gradient. What information about the cost does it ignore, and how does that show up in practice?

<details><summary>Answer</summary>

Curvature (second derivatives): how fast the slope changes and how differently scaled the directions are. Shows up as having to hand-tune the step size, zig-zagging in elongated valleys, and slow convergence near the minimum. Module 3's Gauss-Newton uses (approximate) curvature to fix this.
</details>

**Q4.** "Minimizing mean squared error is maximum likelihood." Under what assumption? If your residuals have occasional huge outliers, what does that tell you about using MSE?

<details><summary>Answer</summary>

Under i.i.d. Gaussian noise with constant variance (−log Gaussian = squared error + constant). Outliers mean the Gaussian assumption is wrong — MSE will overweight them. Use a heavier-tailed likelihood → robust loss (Module 3 NB05), or remove outliers first.
</details>

**Q5.** MAP = MLE + a prior. Give a sensor-fusion example where the prior is essential, and one where it barely matters. What decides which case you're in?

<details><summary>Answer</summary>

Essential: few or uninformative measurements — e.g., estimating a 3D position from a single bearing (depth unobservable), or the first seconds of tracking. Barely matters: thousands of informative measurements of a well-observed quantity. Decided by how much information the data carries relative to the prior (likelihood vs prior covariance).
</details>

**Q6.** Your estimator is unbiased but has huge variance; a colleague's is slightly biased with small variance. Which would you rather have, and how would you decide in a principled way?

<details><summary>Answer</summary>

Often the biased one: what usually matters is total error, MSE = bias² + variance. Decide by comparing expected squared error (on held-out data / simulation). Regularization and priors deliberately trade a little bias for a lot less variance.
</details>

**Q7.** A covariance matrix of a 2D position has a large off-diagonal term. What does the uncertainty ellipse look like, and what practical consequence does the correlation have when you later receive a measurement of **x only**?

<details><summary>Answer</summary>

A tilted, elongated ellipse — errors in x and y move together. Because of the correlation, measuring x also reduces the uncertainty in y (and shifts the y estimate). This is exactly how a Kalman filter (Module 6) updates unmeasured states.
</details>

**Q8.** You propagate uncertainty through a nonlinear function using its Jacobian. When is that trustworthy, when is it not, and how would you check?

<details><summary>Answer</summary>

Trustworthy when the function is nearly linear over the region where the input probability mass lies (small uncertainty relative to curvature). Not when uncertainty is large or the function bends strongly (e.g., polar→Cartesian with large bearing uncertainty → banana-shaped distribution). Check by Monte Carlo: sample inputs, push through `f`, compare the sample covariance.
</details>
