from agents.crl import CRLAgent
from agents.delphic_crl import DelphicCRLAgent
from agents.delphic_wm_crl import DelphicWMCRLAgent
from agents.delphic_wm_pe import DelphicWMPEAgent
from agents.gcbc import GCBCAgent
from agents.gciql import GCIQLAgent
from agents.gcivl import GCIVLAgent
from agents.hiql import HIQLAgent
from agents.qrl import QRLAgent
from agents.sac import SACAgent
from agents.td_infonce import TDInfoNCEAgent

agents = dict(
    crl=CRLAgent,
    delphic_crl=DelphicCRLAgent,
    delphic_wm_crl=DelphicWMCRLAgent,
    delphic_wm_pe=DelphicWMPEAgent,
    gcbc=GCBCAgent,
    gciql=GCIQLAgent,
    gcivl=GCIVLAgent,
    hiql=HIQLAgent,
    qrl=QRLAgent,
    sac=SACAgent,
    td_infonce=TDInfoNCEAgent,
)
