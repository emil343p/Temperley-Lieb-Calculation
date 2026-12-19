# Entanglement spectra of black hole states

Code accompanying *Entanglement of Black Hole States in Quantum Spin Chains*.  
To run it:  
```bash
python -m pip install numpy scipy numba threadpoolctl
python tl_spectrum.py --model so6 --length 32 --threads 12
python tl_spectrum.py --model su2 --max-length 40 --threads 12
```

`--length` is $L$. The output is in `results/` and lists the spectrum with multiplicities and the Rényi entropies. Repeating a command resumes incomplete calculations. See `--help` for other options.

## Additional numerical reductions
The TL reduction is the largest reduction and the only one that is truly necessary. The following two reductions speeds the calculation up.  
**Reflection symmetry.** For SO(6) and even-$n$ SU(2), the folded operator
commutes with the reflection operator, splitting the TL modules and rectangular
maps into reflection-even and reflection-odd sectors. Odd-$n$ SU(2)
uses unsplit modules.  

**Diagram factorization.** At fixed TL sector $k$, grouping the diagrams by
their number $r$ of through-lines gives

$$
\mathcal M_{n,k}=I_w+\sum_{r=k,k+2,\ldots,n-2}A_{r,k}B_{r,k}=I_w+AB.
$$

The maps $A_{r,k}:W_{r,k}\to W_{n,k}$ and $B_{r,k}:W_{n,k}\to W_{r,k}$ sum
the upper and reflected lower half diagrams, respectively. After
concatenating them, $A$ is $w\times c$ and $B$ is $c\times w$, where
$w=\dim W_{n,k}$ and $c=\sum_{r<n}\dim W_{r,k}$ within the chosen sector.
Diagonalizing $I_c+BA$ and restoring $w-c$ additional unit eigenvalues
gives the complete spectrum of $\mathcal M_{n,k}$.

## AI declaration
AI was used in the process of writing this code. 
