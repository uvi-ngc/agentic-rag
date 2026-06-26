from pathlib import Path
from dataclasses import dataclass, field

MANUAL_PATH = "./data_pdf"


@dataclass
class MANUAL_LIST:
    m_path: str
    m_list: list = field(default_factory=list)

    def manual_fetcher(self):
        for m in Path(self.m_path).iterdir():
            self.m_list.append(m.stem)
        return self.m_list


MANUAL_NAMES = MANUAL_LIST(m_path=MANUAL_PATH).manual_fetcher()
