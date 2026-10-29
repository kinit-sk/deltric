BEGIN { FS = "\t" }
/^#/ { next }
NF == 21 {
  n_t = split($NF, t, " ")
  if (n_t >= 3) { lab = t[n_t - 1]; det = t[n_t] } else { lab = "?"; det = "?" }
  c[lab "|" det]++; m++
}
{ tot++ }
END { print "N_fields21", m, "N_all", tot; for (k in c) print c[k], k }
