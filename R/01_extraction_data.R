library(Biobase)   # vérifie d'abord que ça charge sans erreur


url <- "http://research-pub.gene.com/IMvigor210CoreBiologies/packageVersions/IMvigor210CoreBiologies_1.0.0.tar.gz"
download.file(url, "IMvigor210CoreBiologies_1.0.0.tar.gz", mode = "wb")



# Décompresse l'archive .tar.gz dans un nouveau dossier "imvigor_pkg".
# untar() = ouvre l'archive (comme dézipper un .zip).
#   1er argument  : le fichier archive à ouvrir
#   exdir         : le dossier de destination où extraire le contenu
untar("IMvigor210CoreBiologies_1.0.0.tar.gz", exdir = "imvigor_pkg")

# Liste les fichiers présents dans le sous-dossier "data" du package extrait.
# C'est là que se trouve l'objet de données (cds) qu'on veut récupérer.
# list.files() = renvoie les noms des fichiers contenus dans un dossier.
list.files("imvigor_pkg/IMvigor210CoreBiologies/data")



print(head(sort(rowSums(cnt), decreasing = TRUE)))

