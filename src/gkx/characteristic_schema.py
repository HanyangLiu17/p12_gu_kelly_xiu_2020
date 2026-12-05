"""Canonical 94-characteristic names/frequencies from GKX Internet Table A.6.

This catalog is a requirement, not evidence that all formulas are implemented.
Source: https://dachxiu.chicagobooth.edu/download/ML_supp.pdf, pp. 14-16.
"""

CHARACTERISTICS = tuple("""
absacc acc aeavol age agr baspread beta betasq bm bm_ia cash cashdebt cashpr
cfp cfp_ia chatoia chcsho chempia chinv chmom chpmia chtx cinvest convind
currat depr divi divo dolvol dy ear egr ep gma grcapx grltnoa herf hire idiovol
ill indmom invest lev lgr maxret mom12m mom1m mom36m mom6m ms mvel1 mve_ia
nincr operprof orgcap pchcapx_ia pchcurrat pchdepr pchgm_pchsale pchquick
pchsale_pchinvt pchsale_pchrect pchsale_pchxsga pchsaleinv pctacc pricedelay
ps quick rd rd_mve rd_sale realestate retvol roaq roavol roeq roic rsup
salecash saleinv salerec secured securedind sgr sin sp std_dolvol std_turn
stdacc stdcf tang tb turn zerotrade
""".split())

MONTHLY = frozenset("""
baspread beta betasq chmom dolvol idiovol ill indmom maxret mom12m mom1m
mom36m mom6m mvel1 pricedelay retvol std_dolvol std_turn turn zerotrade
""".split())

QUARTERLY = frozenset("""
aeavol cash chtx cinvest ear ms nincr roaq roavol roeq rsup stdacc stdcf
""".split())

ANNUAL = frozenset(CHARACTERISTICS).difference(MONTHLY, QUARTERLY)
MACROS = ("dp", "ep", "bm", "ntis", "tbl", "tms", "dfy", "svar")

if len(CHARACTERISTICS) != 94 or len(set(CHARACTERISTICS)) != 94:
    raise RuntimeError("Characteristic catalog must contain exactly 94 unique fields.")
if len(ANNUAL) != 61 or len(QUARTERLY) != 13 or len(MONTHLY) != 20:
    raise RuntimeError("Characteristic frequencies differ from GKX Section 2.1.")
