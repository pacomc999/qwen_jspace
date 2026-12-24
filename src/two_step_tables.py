"""The facts behind our own two-step questions (data/two_step_extra.json).

Every kind has
    template   the question; {} is filled with a clue that describes the hidden word
    facts      hidden word -> answer. All words of a kind may be swapped for each other
    clues      hidden word -> the clue. A word without a clue only serves as a swap word
make_two_step_extra.py turns this into questions. The facts about countries, states and
elements were compared with the English Wikipedia on 2026-12-24. For the other kinds we only searched the
articles for the key words of most clues and answers. Birth and company countries follow today's borders.
"""


def table(text):
    """Lines "word | answer | clue" to (facts, clues). The clue may be missing."""
    rows = [[part.strip() for part in line.split("|")] for line in text.strip().splitlines()]
    return {r[0]: r[1] for r in rows}, {r[0]: r[2] for r in rows if len(r) > 2}


KINDS = {}


def kind(name, template, text):
    facts, clues = table(text)
    KINDS[name] = {"template": "Fact: " + template, "facts": facts, "clues": clues}


# ---- Countries ----

kind("capital", "The capital of the country where {} is located is", """
    France | Paris | Marseille
    Germany | Berlin | Hamburg
    Italy | Rome | Milan
    Spain | Madrid | Seville
    Portugal | Lisbon | Porto
    Russia | Moscow | Novosibirsk
    Turkey | Ankara | Istanbul
    Egypt | Cairo | Alexandria
    China | Beijing | Shanghai
    Norway | Oslo | Bergen
    Finland | Helsinki | Tampere
    Denmark | Copenhagen | Aarhus
    Thailand | Bangkok | Chiang Mai
    Vietnam | Hanoi | Da Nang
    Australia | Canberra | Melbourne
    Austria | Vienna | Salzburg
    Belgium | Brussels | Antwerp
    Ireland | Dublin | Cork
    Iran | Tehran | Shiraz
    Iraq | Baghdad | Basra
    Kenya | Nairobi | Mombasa
    Morocco | Rabat | Casablanca
    Romania | Bucharest | Timisoara
    Pakistan | Islamabad | Karachi
    Peru | Lima | Cusco
    Nigeria | Abuja | Lagos
""")

kind("language", "The main language spoken in the country where {} is located is", """
    France | French | Bordeaux
    Germany | German | Leipzig
    Italy | Italian | Palermo
    Portugal | Portuguese | Braga
    Greece | Greek | Patras
    Poland | Polish | Gdansk
    Hungary | Hungarian | Debrecen
    Sweden | Swedish | Malmo
    Norway | Norwegian | Stavanger
    Denmark | Danish | Odense
    Turkey | Turkish | Izmir
    Japan | Japanese | Yokohama
    Thailand | Thai | Phuket
    Vietnam | Vietnamese | Hue
    Romania | Romanian | Brasov
    Iran | Persian | Isfahan
    Argentina | Spanish | Rosario
""")

kind("currency", "In the country where {} is located, people pay with a currency called the", """
    Japan | yen | Kyoto
    Brazil | real | Sao Paulo
    Switzerland | franc | Zurich
    Hungary | forint | Budapest
    Poland | zloty | Warsaw
    Thailand | baht | Bangkok
    Vietnam | dong | Hanoi
    India | rupee | Kolkata
    Russia | ruble | Saint Petersburg
    Egypt | pound | Cairo
    Turkey | lira | Ankara
    China | yuan | Shenzhen
    Kenya | shilling | Nairobi
    Korea | won | Busan
    Ireland | euro | Dublin
    Morocco | dirham | Marrakesh
    Nigeria | naira | Lagos
    Ghana | cedi | Accra
    Argentina | peso | Buenos Aires
    Sweden | krona | Stockholm
""")

kind("first letter", "The name of the country where {} is located starts with the letter", """
    France | F | the Eiffel Tower
    Germany | G | the Brandenburg Gate
    Spain | S | the Alhambra
    Peru | P | Machu Picchu
    Egypt | E | the Great Sphinx of Giza
    Japan | J | Mount Fuji
    China | C | the Terracotta Army
    Jordan | J | the ancient city of Petra
    Cambodia | C | the temple of Angkor Wat
    Greece | G | the Acropolis
    Brazil | B | the statue of Christ the Redeemer
    Turkey | T | the Hagia Sophia
    Mexico | M | the pyramid of Chichen Itza
    Russia | R | the Kremlin
    Denmark | D | the Little Mermaid statue
    Netherlands | N | the Anne Frank House
    Belgium | B | the Atomium
    Poland | P | the Wawel Castle
    Canada | C | the CN Tower
    Vietnam | V | Ha Long Bay
    Scotland | S | Loch Ness
    Hungary | H | the Szechenyi thermal bath
    Romania | R | Bran Castle
    Kenya | K | the Maasai Mara
""")

kind("calling code", "To phone someone in the country where {} is located, you first dial the country code +", """
    France | 33 | Toulouse
    Germany | 49 | Frankfurt
    Italy | 39 | Turin
    Japan | 81 | Sapporo
    China | 86 | Guangzhou
    India | 91 | Mumbai
    Russia | 7 | Vladivostok
    Egypt | 20 | Luxor
    Greece | 30 | Heraklion
    Netherlands | 31 | Rotterdam
    Belgium | 32 | Ghent
    Poland | 48 | Krakow
    Sweden | 46 | Gothenburg
    Norway | 47 | Trondheim
    Austria | 43 | Innsbruck
    Switzerland | 41 | Geneva
    Turkey | 90 | Antalya
    Brazil | 55 | Rio de Janeiro
    Mexico | 52 | Guadalajara
    Australia | 61 | Brisbane
    Thailand | 66 | Pattaya
    Iran | 98 | Tabriz
""")

# ---- Elements ----

ELEMENTS = """
    hydrogen | {H} | lightest gas, which the Sun burns as its fuel,
    helium | {He} | gas that makes party balloons float
    lithium | {Li} | light metal that gives rechargeable phone batteries their name
    carbon | {C} | element that diamonds consist of
    neon | {Ne} | noble gas that glows red in advertising signs
    aluminum | {Al} | light metal that soda cans are made of
    silicon | {Si} | element that computer chips are mainly made of
    chlorine | {Cl} | greenish gas used to disinfect swimming pools
    potassium | {K} | metal that bananas are famous for containing
    titanium | {Ti} | strong, light metal named after the giants of Greek mythology
    nickel | {Ni} | metal that gives the American five cent coin its name
    copper | {Cu} | reddish metal that most electrical wires are made of
    zinc | {Zn} | metal used to galvanize steel
    silver | {Ag} | precious metal that is said to kill werewolves
    tin | {Sn} | metal that is melted together with copper to make bronze
    platinum | {Pt} | precious metal that names the award above a gold record
    gold | {Au} | precious metal that everything King Midas touched turned into
    mercury | {Hg} | liquid metal inside old thermometers
    lead | {Pb} | heavy metal in the aprons that protect patients from X-rays
    uranium | {U} | radioactive metal that fuels most nuclear power plants
"""
NUMBERS = dict(H=1, He=2, Li=3, C=6, Ne=10, Al=13, Si=14, Cl=17, K=19, Ti=22, Ni=28, Cu=29, Zn=30, Ag=47, Sn=50, Pt=78,
               Au=79, Hg=80, Pb=82, U=92)
kind("symbol", "The chemical symbol of the {} is", ELEMENTS.format(**{symbol: symbol for symbol in NUMBERS}))
kind("atomic number", "The atomic number of the {} is", ELEMENTS.format(**NUMBERS))

# ---- People ----

kind("first name", "The first name of the {} was", """
    Dickens | Charles | novelist who wrote Oliver Twist
    Orwell | George | novelist who wrote Animal Farm
    Kafka | Franz | writer of The Metamorphosis, in which a man wakes up as an insect,
    Hugo | Victor | novelist who wrote Les Miserables
    Wilde | Oscar | writer of The Picture of Dorian Gray
    Shelley | Mary | novelist who wrote Frankenstein
    Joyce | James | novelist who wrote Ulysses
    Marx | Karl | philosopher who wrote Das Kapital
    Freud | Sigmund | doctor who founded psychoanalysis
    Nietzsche | Friedrich | philosopher who wrote Thus Spoke Zarathustra
    Christie | Agatha | crime writer who invented the detective Hercule Poirot
    Poe | Edgar | poet who wrote The Raven
    Swift | Jonathan | writer of Gulliver's Travels
    Carroll | Lewis | writer of Alice's Adventures in Wonderland
    Picasso | Pablo | painter of Guernica
    Monet | Claude | French painter famous for his water lilies
    Bach | Johann | composer of the Brandenburg Concertos
    Verdi | Giuseppe | composer of the operas Aida and La Traviata
    Tesla | Nikola | Serbian American inventor who championed alternating current
    Edison | Thomas | inventor of the phonograph
    Bell | Alexander | inventor who received the first patent for the telephone
    Nobel | Alfred | chemist who invented dynamite
    Columbus | Christopher | explorer who sailed from Spain to the Americas in 1492
    Smith | Adam | economist who wrote The Wealth of Nations
    Kant | Immanuel | philosopher who wrote the Critique of Pure Reason
    Einstein | Albert
    Darwin | Charles
    Mozart | Wolfgang
""")

kind("leader", "The first name of the {} was", """
    Lincoln | Abraham | American president who issued the Emancipation Proclamation
    Washington | George | first president of the United States
    Jefferson | Thomas | main author of the Declaration of Independence
    Roosevelt | Franklin | American president who introduced the New Deal
    Kennedy | John | American president who was shot in Dallas in 1963
    Nixon | Richard | American president who resigned because of the Watergate scandal
    Reagan | Ronald | former Hollywood actor who became American president in 1981
    Obama | Barack | first Black president of the United States
    Trump | Donald | American president who used to host the television show The Apprentice
    Eisenhower | Dwight | general who commanded the D-Day landings and later became American president
    Truman | Harry | American president who ordered the atomic bombing of Hiroshima
    Churchill | Winston | British prime minister during most of the Second World War
    Thatcher | Margaret | British prime minister known as the Iron Lady
    Mandela | Nelson | first Black president of South Africa
    Hitler | Adolf | dictator of Nazi Germany
    Stalin | Joseph | dictator who led the Soviet Union during the Second World War
    Lenin | Vladimir | leader of the October Revolution in Russia
    Castro | Fidel | leader of the Cuban Revolution
    Caesar | Julius | Roman general who crossed the Rubicon
""")

kind("birth country", "The {} was born in the country of", """
    Picasso | Spain | painter of Guernica
    Monet | France | impressionist painter of the water lilies
    Columbus | Italy | explorer who reached the Americas in 1492
    Marx | Germany | philosopher who wrote Das Kapital
    Bach | Germany | composer of the Brandenburg Concertos
    Verdi | Italy | composer of the opera Aida
    Darwin | England | naturalist who sailed on the Beagle
    Nobel | Sweden | inventor of dynamite
    Fleming | Scotland | doctor who discovered penicillin
    Bell | Scotland | inventor who received the first patent for the telephone
    Joyce | Ireland | author of Ulysses
    Wilde | Ireland | author of The Importance of Being Earnest
    Plato | Greece | philosopher who was a student of Socrates and a teacher of Aristotle
    Castro | Cuba | communist leader who overthrew Batista
    Hitler | Austria | dictator of Nazi Germany
    Hugo | France | author of The Hunchback of Notre-Dame
    Gandhi | India | leader of the Salt March
    Orwell | India | author of Nineteen Eighty-Four
""")

# ---- Companies ----

kind("founder", "The best known founder of the company behind {} has the first name", """
    Apple | Steve | the iPhone
    Microsoft | Bill | the Windows operating system
    Amazon | Jeff | the Kindle
    Facebook | Mark | the social network that Meta runs under a blue logo with a white f
    IKEA | Ingvar | the Billy bookcase
    Ford | Henry | the Mustang and the Model T
    Ferrari | Enzo | the red sports cars with a prancing horse as their logo
    Disney | Walt | Mickey Mouse
    Dell | Michael | the Inspiron and Latitude laptops
    Walmart | Sam | the largest supermarket chain in the United States
    Oracle | Larry
""")

kind("company country", "The company behind {} was founded in the country of", """
    IKEA | Sweden | the Billy bookcase
    Sony | Japan | the PlayStation
    Nintendo | Japan | the video game hero Super Mario
    Toyota | Japan | the Corolla and the Prius
    Volkswagen | Germany | the Beetle and the Golf
    BMW | Germany | the Mini and the X5
    Ferrari | Italy | the red sports cars with a prancing horse as their logo
    LEGO | Denmark | the plastic bricks that children click together
    Nokia | Finland | the indestructible 3310 mobile phone
    Volvo | Sweden | the first cars with a three-point seat belt
    Porsche | Germany | the 911 sports car
    Chanel | France | the perfume No. 5
    Honda | Japan | the Civic and the Accord
    Samsung | South Korea | the Galaxy phones
    Adidas | Germany | the sports shoes with three stripes
""")

# ---- The United States ----

kind("state capital", "The capital of the US state where {} is located is", """
    Texas | Austin | Houston
    Florida | Tallahassee | Miami
    California | Sacramento | San Diego
    Arizona | Phoenix | Tucson
    Georgia | Atlanta | Savannah
    Illinois | Springfield | Chicago
    Nevada | Carson City | Las Vegas
    Colorado | Denver | Aspen
    Michigan | Lansing | Detroit
    Ohio | Columbus | Cleveland
    Tennessee | Nashville | Memphis
    Louisiana | Baton Rouge | New Orleans
    Oregon | Salem | Eugene
    Wisconsin | Madison | Milwaukee
    Massachusetts | Boston | Worcester
    Pennsylvania | Harrisburg | Pittsburgh
    Alaska | Juneau | Anchorage
    Virginia | Richmond | Virginia Beach
    Kentucky | Frankfort | Louisville
    Maryland | Annapolis | Baltimore
    Nebraska | Lincoln | Omaha
    Kansas | Topeka | Wichita
""")

kind("postal code", "The two-letter postal abbreviation of the US state where {} is located is", """
    Texas | TX | Dallas
    Florida | FL | Orlando
    California | CA | Fresno
    Arizona | AZ | Flagstaff
    Nevada | NV | Reno
    Colorado | CO | Boulder
    Ohio | OH | Cincinnati
    Tennessee | TN | Knoxville
    Louisiana | LA | Shreveport
    Wisconsin | WI | Green Bay
    Pennsylvania | PA | Allentown
    Alaska | AK | Fairbanks
    Hawaii | HI | Honolulu
    Michigan | MI | Grand Rapids
    Utah | UT | Salt Lake City
""")

# ---- Calendar and sky ----

kind("month number", "Counting January as month 1, the month {} is month number", """
    February | 2 | of Valentine's Day
    April | 4 | that starts with a day of pranks
    May | 5 | that starts with International Workers' Day
    June | 6 | with the longest day of the year in Europe
    July | 7 | in which Americans celebrate Independence Day
    August | 8 | named after the first Roman emperor
    September | 9 | in which Americans celebrate Labor Day
    October | 10 | of Halloween
    November | 11 | in which Americans celebrate Thanksgiving
    December | 12 | of Christmas
    March | 3
""")

kind("planet number", "Counting outward from the Sun, the {} is planet number", """
    Mercury | 1 | smallest planet
    Venus | 2 | hottest planet
    Earth | 3 | planet with liquid oceans
    Mars | 4 | planet where the rover Curiosity landed
    Jupiter | 5 | largest planet
    Neptune | 8 | planet named after the Roman god of the sea
    Saturn | 6
""")

kind("Greek god", "In Greek mythology, the counterpart of the Roman {} is called", """
    Jupiter | Zeus | king of the gods
    Neptune | Poseidon | god of the sea
    Mars | Ares | god of war
    Venus | Aphrodite | goddess of love
    Mercury | Hermes | messenger of the gods
    Pluto | Hades | god of the underworld
    Diana | Artemis | goddess of the hunt
    Vulcan | Hephaestus | god of fire and the forge
""")

# ---- Animals ----

kind("young animal", "The young of the {} is called a", """
    cow | calf | farm animal that gives us most of our milk
    horse | foal | animal that jockeys ride
    dog | puppy | animal known as man's best friend
    cat | kitten | pet that purrs and hunts mice
    sheep | lamb | farm animal that gives us wool
    goat | kid | bearded farm animal with horns
    lion | cub | animal known as the king of the jungle
    deer | fawn | forest animal with antlers
    frog | tadpole | green amphibian that catches flies with its tongue
    duck | duckling | kind of bird that Donald is in the Disney cartoons
    goose | gosling | bird traditionally roasted for Christmas dinner in Germany
    chicken | chick | bird that lays the eggs we eat for breakfast
    pig | piglet | animal that bacon comes from
    eagle | eaglet | bird on the Great Seal of the United States
    butterfly | caterpillar | insect with colorful wings that comes out of a chrysalis
""")

kind("animal sound", "The typical sound of the {} is called a", """
    cow | moo | farm animal that gives us most of our milk
    dog | bark | animal known as man's best friend
    cat | meow | pet that hunts mice
    lion | roar | animal known as the king of the jungle
    snake | hiss | reptile without legs
    duck | quack | kind of bird that Donald is in the Disney cartoons
    horse | neigh | animal that jockeys ride
    wolf | howl | wild animal that dogs descend from
    frog | croak | green amphibian that catches flies with its tongue
    pig | oink | animal that bacon comes from
    owl | hoot | bird of prey that hunts at night
    bee | buzz | insect that makes honey
""")

kind("legs", "The number of legs of the {} is", """
    ant | 6 | small insect that lives in hills with a queen
    bee | 6 | insect that makes honey
    butterfly | 6 | insect that comes out of a chrysalis
    horse | 4 | animal that jockeys ride
    dog | 4 | animal known as man's best friend
    elephant | 4 | largest land animal
    chicken | 2 | bird that lays the eggs we eat for breakfast
    owl | 2 | bird of prey that hunts at night
    crab | 10 | sea animal with claws that walks sideways
    spider | 8
    snake | 0
""")

# ---- Things ----

kind("color", "The color of the {} is", """
    banana | yellow | fruit that monkeys are famous for eating
    lemon | yellow | sour citrus fruit often squeezed over fish
    carrot | orange | vegetable that Bugs Bunny eats
    pumpkin | orange | vegetable that people carve into lanterns for Halloween
    broccoli | green | vegetable that looks like a tiny tree
    grass | green | plant that covers a football field
    milk | white | drink that cows give
    snow | white | frozen flakes that fall in winter
    salt | white | mineral that is sprinkled on food next to pepper
    coal | black | rock that miners dig up to burn
    blood | red | liquid that the heart pumps
    tomato | red | fruit that ketchup is made from
    strawberry | red | fruit eaten with cream at Wimbledon
    chocolate | brown | sweet that is made from roasted cocoa beans
    sky | blue
""")

kind("team size", "The number of players a team has in play in the sport of {} is", """
    football | 11 | the FIFA World Cup
    baseball | 9 | the New York Yankees
    volleyball | 6 | Olympic teams that hit a ball over a high net with their hands indoors
    rugby | 15 | the New Zealand All Blacks
    hockey | 6 | the Stanley Cup
    cricket | 11 | the Ashes between England and Australia
    basketball | 5
""")
