import os
from dataclasses import dataclass, field

from dotenv import dotenv_values

CONFIG = dotenv_values(".env")
DATABASE_PATH = CONFIG["DATABASE_PATH"]


@dataclass
class MANUAL_LIST:
    m_list: list = field(default_factory=list)

    def manual_fetcher(self):
        with os.scandir(DATABASE_PATH) as it:
            for man in it:
                if man.is_dir():
                    with os.scandir(man) as models:
                        for model in models:
                            if model.is_dir():
                                with os.scandir(model) as years:
                                    for year in years:
                                        self.m_list.append(
                                            f"{man.name}_{model.name}_{year.name}"
                                        )

        return self.m_list


if __name__ == "__main__":
    a = MANUAL_LIST()
    print(a.manual_fetcher())
