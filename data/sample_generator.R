#load Data (pfad anpassen)
train <- read.csv("~/PycharmProjects/analytics_project/data/train.csv" ,sep = "|")
items <- read.csv("~/PycharmProjects/analytics_project/data/items.csv" ,sep = "|")

#Daten ansehen
View(train)
View(items)
View(full_data)

#Daten zusammenführen

full_data <- train %>%
  inner_join(items, by = "pid")

# dplyr Paket laden (enthält die Sampling-Funktionen)
library(dplyr)


# 2. Seed setzen für Reproduzierbarkeit (sehr wichtig!)
# So erhältst du bei jedem Ausführen exakt dasselbe Zufalls-Sample
set.seed(123)

# 3. Sample ziehen
# Variante A: Einen festen Prozentsatz ziehen (z.B. 10% der Daten)
df_sample <- full_data %>% sample_frac(0.1)

# Variante B: Eine exakte Anzahl an Zeilen ziehen (z.B. 5000 Zeilen)
# df_sample <- df_cleaned %>% sample_n(5000)

# Überprüfen, wie groß das Sample nun ist
cat("Anzahl der Zeilen im neuen Sample:", nrow(df_sample), "\n")

# Sample als eigene CSV speichern
write.csv(df_sample, "full_data_sample.csv", row.names = FALSE)

print("Sample erfolgreich erstellt und gespeichert!")
