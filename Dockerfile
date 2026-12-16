FROM odoo:17.0

USER root

RUN pip3 install --no-cache-dir numpy scipy pandas scikit-learn joblib

USER odoo