"""Explicit original WRDS source fields for the raw rebuild, not an author panel.

Legacy CRSP SIZ is intentional for the 1957-2016 replication. CIZ needs a
separately audited adapter before extending beyond the legacy table endpoint.
Never multiply CIZ returns by legacy delisting returns a second time.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    table: str
    columns: tuple[str, ...]
    date_column: str | None = None
    filters: str = ""


def cols(text):
    return tuple(text.split())


SOURCES = {
    "monthly": Source("crsp.msf", cols("""
        permno permco date prc ret retx shrout vol cfacpr cfacshr bid ask
    """), "date"),
    "daily": Source("crsp.dsf", cols("""
        permno date prc ret retx vol shrout bid ask bidlo askhi
    """), "date"),
    "names": Source("crsp.msenames", cols("""
        permno namedt nameendt shrcd exchcd siccd
    """)),
    "delist": Source("crsp.msedelist", cols("permno dlstdt dlret dlretx dlstcd"), "dlstdt"),
    "market_daily": Source("crsp.dsi", cols("date vwretd vwretx ewretd sprtrn"), "date"),
    "market_monthly": Source("crsp.msi", cols("date vwretd vwretx ewretd sprtrn"), "date"),
    "links": Source("crsp.ccmxpf_linktable", cols("""
        gvkey lpermno lpermco linktype linkprim linkdt linkenddt
    """)),
    "sp500": Source("crsp.dsp500list", cols("permno start ending")),
    "annual": Source("comp.funda", cols("""
        gvkey datadate fyear fyr sich naicsh
        at act che lct dlc dltt lt txp txditc pstk pstkrv pstkl ceq seq
        sale revt cogs xsga xrd xad ib ni ebit oibdp nopi spi pi txt txfo txfed txdi
        dp dpc capx oancf fopt wcap invt rect ppent ppegt fatb fatl
        emp csho ajex prcc_f dvc dvt prstkc sstk dvpa scstkc
        dm dcvt cshrc dcpstk intan ivao ivst mib aco ao ap lco lo xint txdb
        indfmt datafmt popsrc consol curcd
    """), "datadate", "indfmt = 'INDL' AND datafmt = 'STD' AND popsrc = 'D' AND consol = 'C'"),
    "quarterly": Source("comp.fundq", cols("""
        gvkey datadate fyearq fqtr rdq atq actq cheq lctq dlcq dlttq
        ceqq seqq pstkq ltq saleq revtq cogsq xsgaq xrdq ibq niq dpq txtq ppentq
        capxy oancfy cshoq prccq ajexq invtq rectq
        indfmt datafmt popsrc consol curcdq
    """), "datadate", "indfmt = 'INDL' AND datafmt = 'STD' AND popsrc = 'D' AND consol = 'C'"),
}
