"""Bibliography for every dataset in :mod:`motorlab.materials`.

Each material carries ``sources`` (keys into :data:`SOURCES`).  ``checked``
says how the numbers got here:

* ``"fetched"``  - transcribed from the cited document on the access date.
* ``"recalled"`` - standard/handbook values entered from memory of the cited
  document; the document itself was not re-read.  Treat as unverified and
  check against the standard before relying on them for tight margins.
* ``"derived"``  - computed here from other cited data (method in ``note``).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class Source:
    key: str
    citation: str
    url: str = ""
    accessed: str = ""
    checked: str = "fetched"
    note: str = ""


_S = [
    Source("cogent_nofp_2002",
           "Cogent Power / Surahammars Bruks AB, 'Non-oriented fully processed electrical "
           "steels' catalogue (2002): typical data tables per grade and EN 10106 guarantees.",
           "https://perso.uclouvain.be/ernest.matagne/ELEC2311/T2006/NOFP.pdf", "2026-12-13"),
    Source("sura_m250_35a", "Cogent / Tata Steel, 'Typical data for SURA M250-35A'.",
           "https://www.tatasteeleurope.com/sites/default/files/m250-35a.pdf", "2026-12-13"),
    Source("cogent_thin_no",
           "Cogent Power, 'Thin non-oriented fully processed electrical steels' "
           "(NO12, NO18, NO20) catalogue.",
           "https://perso.uclouvain.be/ernest.matagne/ELEC2311/T2006/ThinNOFP.pdf", "2026-12-13"),
    Source("en10106", "EN 10106, 'Cold rolled non-oriented electrical steel strip and sheet "
           "delivered in the fully processed state' (conventional densities, stacking factors).",
           checked="recalled"),
    Source("bozorth", "R. M. Bozorth, 'Ferromagnetism', Van Nostrand 1951 (IEEE Press reissue "
           "1993), ch. 4: saturation polarisation and resistivity of Fe-Si vs silicon content.",
           checked="recalled",
           note="Used only to estimate Js for the B-H extrapolation above the datasheet range."),
    Source("hoganas_3p", "Hoganas AB, 'Somaloy 3P material data' (doc. 2273HOG).",
           "https://www.hoganas.com/globalassets/downloads/libary/somaloy_somaloy-3p-material-data_2273hog.pdf",
           "2026-12-13"),
    Source("hoganas_5p", "Hoganas AB, 'Somaloy 5P material data' (doc. 2274HOG).",
           "https://www.hoganas.com/globalassets/downloads/libary/somaloy_somaloy-5p-material-data_2274hog.pdf",
           "2026-12-13"),
    Source("bertotti1988", "G. Bertotti, 'General properties of power losses in soft "
           "ferromagnetic materials', IEEE Trans. Magn. 24(1), 621-630, 1988.", checked="recalled"),
    Source("arnold_neo", "Arnold Magnetic Technologies, 'Sintered Neodymium-Iron-Boron Magnets' "
           "catalogue (rev. 210607): grade tables and physical properties.",
           "https://www.arnoldmagnetics.com/wp-content/uploads/2019/06/Arnold-Neo-Catalog.pdf",
           "2026-12-13"),
    Source("mmpa0100", "MMPA Standard No. 0100-00, 'Standard specifications for permanent "
           "magnet materials', Magnetic Materials Producers Association.",
           "https://www.duramag.com/pdf/MMPA_0100-00.pdf", "2026-12-13"),
    Source("ruoho2007", "S. Ruoho, E. Dlala, A. Arkkio, 'Comparison of demagnetization models "
           "for finite-element analysis of permanent-magnet synchronous machines', IEEE Trans. "
           "Magn. 43(11), 3964-3968, 2007 (exponential knee model).", checked="recalled"),
    Source("magnet_typ", "Typical handbook values (recoil permeability, loop squareness, Hcj "
           "temperature coefficient of SmCo and ferrite) not stated in the cited grade tables.",
           checked="recalled",
           note="Assumptions. Override with supplier data for a real design."),
    Source("astm_b258", "ASTM B258, 'Standard nominal diameters and cross-sectional areas of AWG "
           "sizes of solid round wires': d = 0.005 in * 92^((36-n)/39).", checked="recalled"),
    Source("iec60028", "IEC 60028, 'International standard of resistance for copper' (IACS: "
           "58 MS/m at 20 C, alpha20 = 0.00393 /K, density 8890 kg/m3).", checked="recalled"),
    Source("iec60889", "IEC 60889, 'Hard-drawn aluminium wire for overhead line conductors' "
           "(28.264 nOhm m at 20 C, alpha20 = 0.00403 /K, density 2703 kg/m3).", checked="recalled"),
    Source("elektrisola_iec", "Elektrisola, 'Technical data for enamelled copper wire based on "
           "IEC 60317' (grade 1/2/3 overall diameters, 0.05-0.50 mm).",
           "https://www.elektrisola.com/Attachments/TechnicalDataBySize/ELEKTRISOLA_EnCuWire_IECJIS_Datasheet_eng.pdf",
           "2026-12-13"),
    Source("iec60317_0_1", "IEC 60317-0-1, 'Specifications for particular types of winding wires "
           "- General requirements - Enamelled round copper wire', dimensions table, "
           "0.56-2.00 mm.", checked="recalled",
           note="Sizes above 0.50 mm were entered from memory of the standard; verify."),
    Source("mws_nema", "MWS Wire Industries, 'Copper magnet wire data' (NEMA MW 1000 bare and "
           "single/heavy/triple build diameters, AWG 8-24; resistance and mass).",
           "https://mwswire.com/wp-content/uploads/2024/01/MWS-copper-magnet-wire-data.pdf",
           "2026-12-13"),
    Source("elektrisola_nema", "Elektrisola, 'Technical data for enamelled copper wire based on "
           "NEMA MW 1000C' (single/heavy build diameters, AWG 24-44).",
           "https://www.elektrisola.com/Attachments/TechnicalDataBySize/ELEKTRISOLA_EnCuWire_NEMAinch_Datasheet_eng.pdf",
           "2026-12-13"),
    Source("iec60085", "IEC 60085, 'Electrical insulation - Thermal evaluation and designation' "
           "(thermal classes); IEC 60172 (20 000 h temperature index of winding wires).",
           checked="recalled"),
    Source("enamel_types", "IEC 60317 part numbers and NEMA MW 1000 type numbers of common "
           "enamels.", checked="recalled"),
    Source("insulation_typ", "Typical datasheet values: DuPont Nomex 410, DuPont Kapton HN, "
           "DuPont Teijin Mylar A; generic impregnating varnish and potting epoxy.",
           checked="recalled"),
    Source("thermal_typ", "Typical room-temperature thermophysical properties (Incropera et "
           "al., 'Fundamentals of Heat and Mass Transfer', app. A; ASM Handbook vol. 2).",
           checked="recalled"),
    Source("sutherland", "Sutherland's law for air viscosity and conductivity; F. M. White, "
           "'Viscous Fluid Flow', 3rd ed., McGraw-Hill 2006, ch. 1.", checked="recalled"),
    Source("hashin1962", "Z. Hashin, S. Shtrikman, 'A variational approach to the theory of the "
           "effective magnetic permeability of multiphase materials', J. Appl. Phys. 33, 3125, "
           "1962; applied to windings in N. Simpson, R. Wrobel, P. Mellor, IEEE Trans. Ind. "
           "Appl. 49(6), 2505-2515, 2013.", checked="recalled"),
]
SOURCES: dict[str, Source] = {s.key: s for s in _S}


def cite(*keys: str) -> list[dict]:
    """Full citation records for the given source keys."""
    return [asdict(SOURCES[k]) for k in keys]
